# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import math
import os
from twinkle.data_format.sampling import VLLM_DECISION_FAMILIES
from typing import Any, Dict, List, Optional

#: Decision template families SGLang serves natively; every other decision family has no SGLang
#: pooler and stays on the transformers forward.
SGLANG_DECISION_TEMPLATES = ('kev', 'clef')

#: The decision families vLLM serves natively, as seen from the swift template routing
#: (the tuple is twinkle's engine-side fact).
VLLM_DECISION_TEMPLATES = VLLM_DECISION_FAMILIES

_KEV_TEXT_ARCH = 'Qwen3_5TextModel'
_CLEF_ARCH = 'Qwen3_5ForConditionalGeneration'
_D3_ARCH = 'Qwen3_5Model'


def is_sglang_decision_template(template_name: Optional[str]) -> bool:
    """Whether the decision template family is one SGLang serves natively."""
    return str(template_name or '') in SGLANG_DECISION_TEMPLATES


def is_vllm_decision_template(template_name: Optional[str]) -> bool:
    """Whether the decision template family is one vLLM serves natively."""
    return str(template_name or '') in VLLM_DECISION_TEMPLATES


def _config_architectures(model_path: str) -> Optional[List[str]]:
    path = os.path.join(model_path, 'config.json')
    if not os.path.isfile(path):
        return None
    import json

    with open(path) as f:
        return json.load(f).get('architectures')


def validate_sglang_decision_checkpoint(model_path: str, family: str) -> None:
    """Check the checkpoint is in the format SGLang's decision loaders read.
    Raises ``ValueError`` with the exact gap otherwise
    """
    if model_path is None or not os.path.isdir(model_path):
        raise ValueError(f'sampler=sglang with template {family!r} serves a local decision checkpoint '
                         f'directory, got {model_path!r}. Point --model at a {family} checkpoint in the '
                         'SGLang decision format.')

    if family == 'kev':
        # A Kev LoRA release (no config.json) is served through the base its head.pt
        # pins; a full release carries its own Qwen3_5TextModel config.
        if not os.path.isfile(os.path.join(model_path, 'head.pt')):
            raise ValueError(f'{model_path!r} has no head.pt: SGLang recognises a kev checkpoint by its '
                             'pointer head file. Point --model at a Kev release (backbone saved without '
                             'an LM head plus head.pt, or a LoRA release whose head.pt pins its base).')
        archs = _config_architectures(model_path)
        if archs is not None and archs != [_KEV_TEXT_ARCH]:
            raise ValueError(f'{model_path!r} config architectures {archs} is not [{_KEV_TEXT_ARCH!r}]: '
                             'SGLang detects a full kev checkpoint by the bare text-model architecture '
                             '(backbone without an LM head). Re-export the merged checkpoint with '
                             f'architectures [{_KEV_TEXT_ARCH!r}] and head.pt beside the weights.')
        if archs is None:
            import torch

            meta = torch.load(os.path.join(model_path, 'head.pt'), map_location='cpu', weights_only=True)
            if 'base' not in meta:
                raise ValueError(f'{model_path!r} is an adapter-only kev checkpoint whose head.pt does '
                                 'not pin a base (no "base" key), which SGLang cannot resolve. Serve a '
                                 'full kev release, or merge the adapter into its base first.')
        return

    if family == 'clef':
        missing = [
            name for name in ('joint_head_config.json', 'joint_head.safetensors')
            if not os.path.isfile(os.path.join(model_path, name))
        ]
        if missing:
            raise ValueError(f'{model_path!r} has no {"/".join(missing)}: SGLang recognises a clef '
                             'checkpoint by its joint schema head files (joint_head_config.json + '
                             'joint_head.safetensors beside the backbone weights).')
        archs = _config_architectures(model_path)
        if archs is not None and archs != [_CLEF_ARCH]:
            raise ValueError(f'{model_path!r} config architectures {archs} is not [{_CLEF_ARCH!r}]: '
                             'SGLang detects a clef checkpoint by the Qwen3.5 conditional-generation '
                             'architecture. Re-export the merged checkpoint with architectures '
                             f'[{_CLEF_ARCH!r}] and the joint head files beside the weights.')
        return

    raise ValueError(f'unknown SGLang decision family {family!r}')


def validate_vllm_decision_checkpoint(model_path: str, family: str) -> None:
    """Check the checkpoint is in the layout vLLM's native decision implementation loads, and that
    the installed vLLM implements the family. Raises ``ValueError`` with the exact gap otherwise.
    """
    if model_path is None or not os.path.isdir(model_path):
        raise ValueError(f'sampler=vllm with template {family!r} serves a local decision checkpoint '
                         f'directory, got {model_path!r}. Point --model at a {family} checkpoint in the '
                         'vLLM decision format.')

    from vllm.model_executor.models.registry import ModelRegistry

    supported = ModelRegistry.get_supported_archs()

    if family == 'd3':
        # vLLM detects a d3 checkpoint by the bare Qwen3.5 backbone architecture plus its
        # decision_config.json / readout.safetensors answer-code readout.
        required = ('decision_config.json', 'readout.safetensors')
        arch = [_D3_ARCH]
        implementation = 'D3ForSequenceClassification'
    elif family == 'clef':
        # vLLM detects a clef checkpoint by its joint schema head files beside a standard
        # Qwen3.5 conditional-generation backbone.
        required = ('joint_head_config.json', 'joint_head.safetensors')
        arch = [_CLEF_ARCH]
        implementation = 'ClefFlashForJointSchema'
    else:
        raise ValueError(f'unknown vLLM decision family {family!r}')

    missing = [name for name in required if not os.path.isfile(os.path.join(model_path, name))]
    if missing:
        raise ValueError(f'{model_path!r} has no {"/".join(missing)}: vLLM recognises a {family} checkpoint '
                         f'by {required[0]} beside the backbone weights (a {implementation} release).')
    archs = _config_architectures(model_path)
    if archs is not None and archs != arch:
        raise ValueError(f'{model_path!r} config architectures {archs} is not {arch}: vLLM detects the '
                         f'{family} checkpoint by the {arch[0]!r} architecture. Point --model at the '
                         'release checkpoint as published.')
    if implementation not in supported:
        raise ValueError(f'the installed vLLM has no {implementation}: its registry does not list the '
                         f'architecture. Upgrade vLLM to a release serving {family} decision checkpoints '
                         '(>= 0.33.0).')


def _softmax(logits: List[float]) -> List[float]:
    top = max(logits)
    weights = [math.exp(value - top) for value in logits]
    total = math.fsum(weights)
    if total <= 0 or not all(math.isfinite(value) for value in [*weights, total]):
        raise RuntimeError(f'decision logits are not finite: {logits!r}')
    return [weight / total for weight in weights]


def row_predictions(logits: List[float], n_options: List[int]) -> List[Dict[str, Any]]:
    """Flat per-option logits -> one ``{'index', 'probs'}`` dict per question.

    ``n_options`` is the per-question option count from ``PoolingResponse.meta``; the shape
    matches ``Template.decode_decision``'s per-record predictions.
    """
    if len(logits) != sum(n_options):
        raise RuntimeError(f'the decision head scored {len(logits)} options, but the record has '
                           f'{sum(n_options)} ({n_options}); the backend dropped part of the layout.')
    predictions: List[Dict[str, Any]] = []
    offset = 0
    for count in n_options:
        scores = [float(value) for value in logits[offset:offset + count]]
        offset += count
        probs = _softmax(scores)
        predictions.append({'index': probs.index(max(probs)), 'probs': probs})
    return predictions
