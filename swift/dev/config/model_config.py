# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union

from .base import Config


@dataclass
class ModelConfig(Config):
    """Model path, architecture, dtype, and device mapping."""

    model: Optional[str] = None
    model_type: Optional[str] = None
    model_revision: Optional[str] = None
    # Override the family's trust_remote_code declaration for checkpoint custom code; None keeps it.
    trust_remote_code: Optional[bool] = None
    task_type: Literal['causal_lm', 'seq_cls', 'embedding', 'reranker', 'generative_reranker', 'decision', None] = None
    torch_dtype: Literal['bfloat16', 'float16', 'float32', None] = None
    attn_impl: Optional[str] = None
    experts_impl: Optional[str] = None
    enable_kernel: bool = False
    new_special_tokens: List[str] = field(default_factory=list)
    num_labels: Optional[int] = None
    problem_type: Literal['regression', 'single_label_classification', 'multi_label_classification', None] = None
    rope_scaling: Optional[Union[Dict[str, Any], str]] = None
    max_model_len: Optional[int] = None
    max_memory: Optional[Dict[str, Any]] = None
    local_repo_path: Optional[str] = None
    # Extra kwargs forwarded to from_pretrained (JSON object or file); the escape hatch for a model
    # whose loading needs something this config does not name.
    model_kwargs: Optional[Dict[str, Any]] = None
    # Vision-tower attention, which often supports a different set than the language tower.
    vit_attn_impl: Optional[str] = None
    # Vision preprocessing overrides (min_pixels, max_pixels, fps, ...) keyed by the lowercase
    # constant names of the model's vision_process module; takes priority over the env fallback.
    vision_process_kwargs: Optional[Dict[str, Any]] = None
    # Build only the language tower (train a multimodal checkpoint on text alone).
    language_model_only: bool = False
    # Tie the MTP heads' weights to the main output embedding instead of their own.
    mtp_shared_weights: bool = False
    init_strategy: Literal['zero', 'uniform', 'normal', 'xavier_uniform', 'xavier_normal', 'kaiming_uniform',
                           'kaiming_normal', 'orthogonal', None] = None

    # === Multi-Token Prediction (Megatron only) ===
    # Depths from the checkpoint; unset silently drops the MTP weights on load.
    mtp_num_layers: Optional[int] = None
    # MTP loss weight against the main loss
    mtp_loss_scaling_factor: Optional[float] = None
    mtp_freeze: bool = False
    # Stop the MTP gradient at the main hidden states: only the heads
    # learn; safer for RL -- the policy is provably unaffected.
    mtp_decoder_input_detach: bool = False
    # Full-finetune checkpoints without MTP keys fail loud unless this is set; opt in to train the
    # MTP heads from random init on a base model that ships no MTP weights.
    mtp_allow_random_init: bool = False

    # === FP4 low-precision training (Megatron only) ===
    # Only 'e2m1'; params quantized too only with fp4_param_gather. Needs Blackwell + TE >= 2.7.
    fp4_format: Optional[Literal['e2m1']] = None
    # Only NVFP4 block scaling is wired, matching legacy.
    fp4_recipe: Literal['nvfp4'] = 'nvfp4'
    # Keep the *parameters* in FP4 and all-gather them as FP4; requires fp4_format and the
    # distributed optimizer (the only one that re-quantizes master shards back into them).
    fp4_param_gather: bool = False

    # === FP8 low-precision training (Megatron only) ===
    # 'e4m3' throughout, or 'hybrid' (e4m3 forward, e5m2 backward); mutually exclusive with FP4.
    fp8_format: Optional[Literal['e4m3', 'hybrid']] = None
    # 'delayed' scales from an amax history; 'blockwise' round-trips DeepSeek FP8 checkpoints;
    # 'tensorwise' per tensor per step; 'mxfp8' is Blackwell-only.
    fp8_recipe: Literal['tensorwise', 'delayed', 'mxfp8', 'blockwise'] = 'delayed'
    # Same requirement as its FP4 counterpart (distributed optimizer only).
    fp8_param_gather: bool = False
    # 1024 is legacy Megatron-SWIFT's default, NOT megatron's (1): the two knobs change numerics,
    # so an identical-looking config must train identically on dev and legacy.
    fp8_amax_history_len: int = 1024
    # 'max' is legacy's default; megatron's is 'most_recent' (same rationale as above).
    fp8_amax_compute_algo: Literal['most_recent', 'max'] = 'max'

    @staticmethod
    def _split_model_ref(value: str) -> tuple:
        """Split a model reference into ``(scheme, kind, normalized_id)``.

        ``scheme`` is the explicit hub/protocol prefix (``hf`` / ``ms`` / ``oss`` ...), ``kind``
        distinguishes a filesystem path from a portable hub id, and local paths are normalized so
        equivalent spellings compare equal. A hub id keeps its ``:subfolder`` suffix because that
        selects a different checkpoint inside the repository.
        """
        from swift.dev.utils.hub import split_hub_scheme

        text = str(value).strip()
        scheme_hf, bare = split_hub_scheme(text)
        if scheme_hf is not None:
            scheme = 'hf' if scheme_hf else 'ms'
        else:
            scheme_name, sep, _ = text.partition('://')
            if sep and scheme_name:
                scheme = scheme_name.lower()
                bare = text
            else:
                scheme = None
                bare = text
        expanded = os.path.expanduser(bare)
        if os.path.isabs(expanded) or expanded.startswith(('./', '../')) or os.path.exists(expanded):
            return scheme, 'path', os.path.normcase(os.path.normpath(os.path.abspath(expanded)))
        return scheme, 'id', bare.rstrip('/')

    def _is_same_checkpoint(
        self,
        model_id: Optional[str],
        *,
        model_revision: Optional[str] = None,
        model_type: Optional[str] = None,
    ) -> bool:
        """Whether ``model_id`` names the policy's own checkpoint (same reference and revision).

        A missing role revision inherits the policy's, so only an explicit mismatch is different.
        The comparison strips hub schemes (while refusing conflicting explicit schemes), normalizes
        local paths, keeps any subfolder suffix, and honors a conflicting explicit ``model_type``.
        """
        if not model_id:
            return False
        if model_type is not None and self.model_type is not None and model_type != self.model_type:
            return False
        effective_revision = self.model_revision if model_revision is None else model_revision
        if str(effective_revision) != str(self.model_revision):
            return False
        candidate_scheme, candidate_kind, candidate_id = self._split_model_ref(model_id)
        stored_scheme = getattr(self, '_model_scheme', None)
        for reference in (self.model, getattr(self, '_model_id_or_path', None)):
            if not reference:
                continue
            policy_scheme, policy_kind, policy_id = self._split_model_ref(reference)
            if candidate_kind != policy_kind or candidate_id != policy_id:
                continue
            if candidate_scheme and policy_scheme and candidate_scheme != policy_scheme:
                continue
            if candidate_scheme and not policy_scheme and candidate_kind == 'id':
                if not stored_scheme or candidate_scheme != str(stored_scheme).lower():
                    continue
            return True
        return False
