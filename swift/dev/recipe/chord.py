# Copyright (c) ModelScope Contributors. All rights reserved.
"""CHORD's expert data and two losses on one trainable model."""

from __future__ import annotations
import math
from copy import copy
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from twinkle.data_format import InputFeature

    from swift.dev.config import DatasetConfig, RLConfig
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.template import Template


def build_chord_loader(dataset_config: DatasetConfig, rl_config: RLConfig, template: Template):
    """A one-row-per-step loader over the expert data; the loop draws ``next_batch(size)`` from it.

    ``chord_sft_dataset`` is loaded like any other dataset and read through a twinkle DataLoader
    (``build_lazy_dataloader``): a row is encoded when a block draws it, the order follows the dataset
    seed / shuffle flags, and the position is the loader's own (``get_state`` / ``load_state``).
    """
    from swift.dev.builder import build_lazy_dataloader, load_prompt_only_rows

    chord_config = copy(dataset_config)
    chord_config.dataset = list(rl_config.chord_sft_dataset)
    chord_config.val_dataset = []
    if chord_config.streaming:
        raise ValueError('chord_sft_dataset cannot be streamed: the expert stream resumes by row position.')
    rows = load_prompt_only_rows(chord_config, None, split_dataset_ratio=0.0)
    if not len(rows):
        raise ValueError('chord_sft_dataset produced no rows.')
    loader = build_lazy_dataloader(
        rows, template.encode, seed=chord_config.data_seed, shuffle=chord_config.train_dataloader_shuffle)
    return loader


def chord_forward_backward(
    model: TrainingModel,
    rl_config: RLConfig,
    forward_kwargs: dict,
    chord_fn: Callable[[], list[InputFeature]],
    *,
    step: int,
    num_micro_batches: int,
) -> None:
    """Accumulate both weighted losses; only the second forward finalizes gradients."""
    overlap = {"loss_key", "loss_weight", "finalize_gradients", "kind"} & set(forward_kwargs)
    if overlap:
        raise ValueError(f"forward kwargs duplicate explicit loss controls: {sorted(overlap)}")
    warmup = int(rl_config.chord_mu_warmup_steps or 0)
    decay = int(rl_config.chord_mu_decay_steps or 0)
    peak = float(rl_config.chord_mu_peak or 0.0)
    valley = float(rl_config.chord_mu_valley or 0.0)
    if warmup > 0 and step < warmup:
        mu = peak * step / warmup
    elif decay == 0 or step >= warmup + decay:
        mu = valley
    else:
        mu = valley + (peak - valley) * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / decay))
    model.forward_backward(**forward_kwargs, loss_key="grpo", loss_weight=1.0 - mu, finalize_gradients=False)
    sft_inputs = chord_fn()
    sft_micro_batch_size = len(sft_inputs) // model.device_mesh.data_world_size
    for _ in range(num_micro_batches - 1):
        sft_inputs.extend(chord_fn())
    model.forward_backward(
        inputs=sft_inputs,
        gradient_accumulation_steps=1,
        kind="sft",
        micro_batch_size=sft_micro_batch_size,
        loss_key="sft",
        loss_weight=mu,
        finalize_gradients=True,
        **{
            key: forward_kwargs[key]
            for key in ("dynamic_batching", "max_tokens_per_micro_batch", "packing_algorithm", "micro_batch_order")
            if key in forward_kwargs
        },
    )
