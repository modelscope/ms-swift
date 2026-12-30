# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from swift.dev.recipe.utils import StepState

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config import TrainConfig

logger = get_logger()


def micro_batch_config_from(train_config: 'TrainConfig') -> Dict[str, Any]:
    """Derive the model's micro-batching options from ``train_config``.

    Pass every knob: ``micro_batch_order`` always applies; the dynamic fields ride along only
    when ``dynamic_batching`` is on.
    """
    options: Dict[str, Any] = {
        'micro_batch_size': train_config.per_device_train_batch_size,
        'micro_batch_order': train_config.micro_batch_order,
    }
    if train_config.dynamic_batching:
        options.update(
            dynamic_batching=True,
            max_tokens_per_micro_batch=train_config.max_tokens_per_micro_batch,
            packing_algorithm=train_config.packing_algorithm,
        )
    return options


def balance_update(
    state: StepState,
    update: List[Any],
    lengths: Optional[List[int]],
    *,
    micro_batch_kwargs: Optional[Dict[str, Any]] = None,
    group_size: int = 1,
) -> Tuple[List[Any], Dict[str, float]]:
    """Reorder one optimizer batch's trajectories so ``slice_dp`` splits the workload evenly.

    Callers must use the returned list: per-sample signals ride the trajectories. Skipped (order
    kept, no metrics) when ``state.dp_balance`` is off, ``lengths`` is None, or DP=1 / uneven
    batches. The PPO value model is never reordered: its token mean is not permutation-invariant.
    """
    if not getattr(state, 'dp_balance', False) or lengths is None:
        return update, {}
    from twinkle.model import MicroBatchConfig
    from twinkle.model.dp_balance import plan_dp_balance_for_lengths

    if len(lengths) != len(update):
        raise ValueError(f'batch balancing needs one row length per trajectory ({len(lengths)} for {len(update)}).')
    plan = plan_dp_balance_for_lengths(
        lengths,
        state.model.device_mesh.data_world_size,
        padding_free=state.padding_free,
        micro_batch_config=MicroBatchConfig.from_kwargs(dict(micro_batch_kwargs or {})),
        **({
            'group_size': group_size
        } if group_size > 1 else {}),
    )
    return [update[index] for index in plan.order], dict(plan.metrics)


def _group_rows(episode_ids: List[Any], group_size: int) -> Optional[List[int]]:
    """The row count of every prompt group, or ``None`` when every episode is one row.

    A run of equal ``episode_id`` is one episode; ``group_size`` consecutive episodes form one
    prompt group, which must stay whole on one rank.
    """
    episodes: List[int] = []
    for index, episode_id in enumerate(episode_ids):
        if index and episode_id == episode_ids[index - 1]:
            episodes[-1] += 1
        else:
            episodes.append(1)
    if len(episodes) % group_size:
        raise ValueError(f'{len(episodes)} episodes cannot form whole prompt groups of {group_size}')
    if all(count == 1 for count in episodes):
        return None
    return [sum(episodes[start:start + group_size]) for start in range(0, len(episodes), group_size)]


def balance_lanes(
    state: StepState,
    trajs: List[Any],
    lengths: Optional[List[int]],
    *,
    group_size: int,
    micro_batch_kwargs: Optional[Dict[str, Any]] = None,
    episode_ids: Optional[List[Any]] = None,
) -> Tuple[List[Any], Optional[List[int]], Optional[List[int]]]:
    """Plan the DP-balanced order for the whole-batch forwards (reference/teacher/old-logps lanes).

    Returns ``(permuted, order, restore)``: feed the lanes ``permuted``, permute row-aligned
    arguments with ``order``, and map returned rows back with ``restore``. Prompt groups of
    ``group_size`` episodes move as blocks. ``(trajs, None, None)`` keeps the caller's order when
    balancing is off, lengths are missing, or groups cannot stay whole on equal ranks.
    """
    if not getattr(state, 'dp_balance', False) or not lengths:
        return trajs, None, None
    if len(lengths) != len(trajs):
        raise ValueError(f'lane balancing needs one row length per trajectory ({len(lengths)} for {len(trajs)}).')
    rows = None
    if group_size > 1:
        ids = episode_ids if episode_ids is not None else [t.get('episode_id') for t in trajs]
        rows = _group_rows(ids, group_size)
    from twinkle.model import MicroBatchConfig
    from twinkle.model.dp_balance import plan_dp_balance_for_lengths

    try:
        plan = plan_dp_balance_for_lengths(
            lengths,
            state.model.device_mesh.data_world_size,
            padding_free=state.padding_free,
            micro_batch_config=MicroBatchConfig.from_kwargs(dict(micro_batch_kwargs or {})),
            group_size=group_size,
            group_rows=rows)
    except ValueError as exc:
        logger.warning('DP lane balancing skipped for this batch (%s); the forwards keep the caller order.', exc)
        return trajs, None, None
    restore = [0] * len(plan.order)
    for position, index in enumerate(plan.order):
        restore[index] = position
    return [trajs[index] for index in plan.order], plan.order, restore


def optimizer_batch_slices(num_samples: int, train_batch_size: int, ga: int):
    """Yield full GA update windows, dropping samples that cannot fill one GBS."""
    update_batch_size = train_batch_size * ga
    usable = (num_samples // update_batch_size) * update_batch_size
    for start in range(0, usable, update_batch_size):
        yield start, start + update_batch_size


def grouped_training_batches(dataloader: Any, ga: int):
    """Yield concatenated samples and their dataloader batch count, keeping the final shorter group."""
    group, count = [], 0
    for batch in dataloader:
        group.extend(batch)
        count += 1
        if count == ga:
            yield group, count
            group, count = [], 0
    if group:
        # trailing partial group
        yield group, count


def eval_batches(dataloader, eval_iters: int):
    """Limit evaluation and calibration to the same number of complete dataloader batches."""
    from itertools import islice

    yield from islice(dataloader, eval_iters if eval_iters > 0 else None)
