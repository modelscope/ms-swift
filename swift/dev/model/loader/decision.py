# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import json
import os
import torch
from contextlib import contextmanager
from functools import wraps
from threading import RLock
from transformers import PretrainedConfig, PreTrainedModel
from twinkle.utils.transformers_utils import is_flash_attention_implementation
from types import MethodType
from typing import Any, Dict, Optional, Tuple, Type

from swift.dev.model.decision_branch import (OPT_CLOSE, OPT_OPEN, add_option_tokens, branch_questions, find_rope_owner,
                                             grad_ckpt_disabled, is_hybrid, kev_branch_enabled, kev_forward_branch,
                                             prefix_inputs, rope_positions, rows_from_ids)
from swift.dev.model.decision_head import (ClefJointSchemaHead, D3ReadoutHead, H2OReadoutHead, JevVerbalizerHead,
                                           KevPointerHead, LayaHead, OmniJevHead, ScoringHead, StartLuxInstantHead,
                                           StartLuxLetterHead, Thx02ReadoutHead, load_d3_config, load_h2o_labels,
                                           load_thx02_decision_config, maybe_load_trained_scoring_head,
                                           resolve_h2o_two_way, validate_d3_weights)
from swift.dev.utils import get_logger
from .base import ModelArch, ModelLoader, register_model
from .qwen import Qwen3_5Loader

logger = get_logger()


def _is_text_layout(config: PretrainedConfig) -> bool:
    """True for the family's text-only checkpoints (a bare ``Qwen3_5TextConfig``)."""
    return str(getattr(config, 'model_type', '')).lower() == 'qwen3_5_text'


def _is_moe_layout(config: PretrainedConfig) -> bool:
    """True for the family's MoE checkpoints (top-level ``model_type: qwen3_5_moe``)."""
    return str(getattr(config, 'model_type', '')).lower() == 'qwen3_5_moe'


def _register_thx02_autoconfig() -> None:
    """Teach ``AutoConfig`` the ``thx02`` model_type (idempotent; module import time).

    THX-02's top-level config nests the Qwen3.5 backbone under ``backbone_config``; registering a
    ``Qwen3_5Config`` subclass keeps plain ``AutoConfig.from_pretrained`` consumers working. On
    transformers < 5 the backbone class is absent, so skip registration rather than break imports.
    """
    try:
        from transformers import Qwen3_5Config
    except ImportError:
        return
    from transformers import AutoConfig

    class Thx02BackboneConfig(Qwen3_5Config):
        model_type = 'thx02'

        def __init__(self, backbone_config=None, **kwargs):
            kwargs.pop('architectures', None)
            if backbone_config:
                merged = dict(backbone_config)
                merged.update(kwargs)
                kwargs = merged
            super().__init__(**kwargs)

    AutoConfig.register('thx02', Thx02BackboneConfig)


_register_thx02_autoconfig()


def get_original_forward(module):
    """The module's pre-patch forward."""
    if hasattr(module, '_old_forward'):  # device_map + decision
        return module._old_forward
    return module.forward


def patch_module_forward(module, new_forward):
    """Replace ``module.forward`` with ``new_forward`` bound to the module, once per module.

    A ``device_map``-loaded module keeps its callable under ``_old_forward`` (hooks dispatch
    through ``forward``), so the replacement goes there; ``get_original_forward`` reads whichever
    this function left in place.
    """
    if getattr(module, '_patched', False):
        return
    module._patched = True
    new_forward_bound = MethodType(new_forward, module)
    if hasattr(module, '_old_forward'):
        module._old_forward = new_forward_bound
    else:
        module.forward = new_forward_bound


def _tokenizer_of(processor) -> Any:
    """The processor's tokenizer, or the processor itself when it already is one."""
    from swift.dev.template.processor import unwrap_tokenizer

    return unwrap_tokenizer(processor)


class ScoringLoader(ModelLoader):
    """The shared construction rule: backbone first, then this family's :class:`ScoringHead`"""

    task_type = 'decision'
    head_cls = None  # subclasses declare
    #: Allowed packing backends. None adds no restriction, an empty tuple disables packing.
    packing_attn_impls: Optional[Tuple[str, ...]] = None

    @classmethod
    def validate_packing_config(cls, model_config, template_config, dataset_config) -> None:
        """Family-specific validation hook run when packing / padding_free is enabled."""
        return None

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        model = self.build_backbone(model_dir, config, processor, **kwargs)
        head = self.build_head(model, model_dir, config, processor)
        self._attach_and_load(model, head, model_dir)
        return model

    def build_backbone(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        """The backbone construction alone; families with a second checkpoint layout override this,
        keeping the head build / attach / trained-head reload tail shared."""
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_head(self, model: PreTrainedModel, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        if self.head_cls is None:
            raise NotImplementedError(f'{type(self).__name__} must set `head_cls` or override `build_head`.')
        return self.head_cls.from_pretrained(model_dir, model=model, config=config)

    def _attach_and_load(self, model: PreTrainedModel, head: ScoringHead, model_dir: str) -> None:
        """Shared loader tail: attach the head, then overlay any trained head checkpoint."""
        self.attach_scoring_head(model, head)
        maybe_load_trained_scoring_head(model, model_dir)

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        """Attach the head for the forward-layer readout dispatch -- no forward patching.

        Placement rules (dtype/device alignment, dual head names, output-embedding wiring) live on
        the decision task's spec (``twinkle.model.tasks.Decision``); this loader only supplies the head.
        """
        from twinkle.model.tasks import get_task_spec_obj

        get_task_spec_obj('decision').attach_transformers(model, head)

    def _attach_task_forward(self, model: PreTrainedModel, dispatcher, dispatch: Dict[str, Any]) -> None:
        """Install a load-time custom task forward (the 'task_forward' readout kind).

        For families that drive the backbone themselves (branch passes over a shared KV prefix, or
        reading past the top-level lm_head). The forward is marked ``task_forward`` so twinkle's
        dispatch takes the plain call and lets it consume the batch's decision meta itself.
        """
        origin_forward = get_original_forward(model)

        @wraps(origin_forward.__func__ if hasattr(origin_forward, '__func__') else origin_forward)
        def new_forward(self, *args, **kwargs):
            return dispatcher(self, *args, **dispatch, **kwargs)

        patch_module_forward(model, new_forward)
        model.task_forward = new_forward

    def task_head_loader(self) -> Tuple[str, str]:
        """The ``(module, class)`` name pair a twinkle worker replays ``build_task_head`` on.

        A built head (live tensors) cannot cross the Ray worker boundary, so builders ship this
        name; the worker rebuilds the head from the local model path / config / tokenizer and
        attaches it.
        """
        return type(self).__module__, type(self).__name__

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        """Worker-side head build (classmethod: no loader instance on the worker).

        The default replays the family's ``head_cls.from_pretrained``; families whose head needs
        the tokenizer override. Transformers-only ``task_forward`` families override with a raise.
        """
        if cls.head_cls is None:
            raise NotImplementedError(f'{cls.__name__} must set `head_cls` or override `build_task_head`.')
        return cls.head_cls.from_pretrained(model_dir, config=config)

    @staticmethod
    def _match_head_dtype_device(model: PreTrainedModel, head: ScoringHead) -> ScoringHead:
        # Thin alias: the alignment rule lives on the decision task's spec (single source);
        # the task_forward families' attach overrides still need it locally.
        from twinkle.model.tasks import get_task_spec_obj

        return get_task_spec_obj('decision').align_head(model, head)


@register_model
class JevLoader(ScoringLoader, Qwen3_5Loader):
    """JEV: Qwen3.5 backbone + a verbalizer head reading option-token logits.

    One family, three checkpoint layouts: JEV-27B-VL ships the full multimodal layout (``qwen3_5``),
    JEV-9B / JEV-27B ship the text-only one (``qwen3_5_text``, a bare ``Qwen3_5ForCausalLM``
    checkpoint with no visual tower), and JEV-35B ships the multimodal MoE one (``qwen3_5_moe``,
    ``Qwen3_5MoeForConditionalGeneration``); the layout is detected from the loaded config.
    """

    model_type = 'jev'
    head_cls = JevVerbalizerHead
    models = ['autotrust/JEV-9B', 'autotrust/JEV-27B', 'autotrust/JEV-27B-VL', 'autotrust/JEV-35B']
    # A decision family is a behaviour variant of its backbone: reachable by id match or explicit
    # `--model_type` only; architecture reverse lookup must keep landing on the base family (qwen3_5).
    template = 'jev'
    architectures = ()
    requires = ['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord']
    tags = ['vision', 'decision']

    @property
    def model_arch(self) -> ModelArch:
        if self.model_info is not None and _is_text_layout(self.model_info.config):
            return ModelArch()
        if getattr(self, '_text_layout', False):
            return ModelArch()
        return super().model_arch

    def process_config(self, config: PretrainedConfig) -> PretrainedConfig:
        self._text_layout = _is_text_layout(config)
        return config

    @classmethod
    def resolve_model_cls(cls, config=None) -> type:
        """Layout-aware: text-only checkpoints (``qwen3_5_text``) load ``Qwen3_5ForCausalLM`` and MoE
        ones (``qwen3_5_moe``) ``Qwen3_5MoeForConditionalGeneration``, matching ``build_backbone``;
        the declared default is the dense multimodal class. The weightless dummy build bypasses
        ``build_backbone``, so it resolves the class here; without a config the default stands."""
        if config is not None and _is_text_layout(config):
            from transformers import Qwen3_5ForCausalLM

            return Qwen3_5ForCausalLM
        if config is not None and _is_moe_layout(config):
            from transformers import Qwen3_5MoeForConditionalGeneration

            return Qwen3_5MoeForConditionalGeneration
        return super().resolve_model_cls()

    def build_backbone(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        if _is_moe_layout(config):
            from transformers import Qwen3_5MoeForConditionalGeneration

            return Qwen3_5MoeForConditionalGeneration.from_pretrained(model_dir, config=config, **kwargs)
        if not _is_text_layout(config):
            return super().build_backbone(model_dir, config, processor, **kwargs)
        from transformers import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM.from_pretrained(model_dir, config=config, **kwargs)


@register_model
class ClefLoader(ScoringLoader, Qwen3_5Loader):
    """Clef: Qwen3.5 backbone + a joint schema head (clef-flash shares the layout and template)."""

    model_type = 'clef'
    head_cls = ClefJointSchemaHead
    models = ['Cloudflare/clef', 'Cloudflare/clef-flash']
    template = 'clef'
    architectures = ()
    requires = ['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord']
    tags = ['vision', 'decision']


@register_model
class OmniJevLoader(ScoringLoader, Qwen3_5Loader):
    """OmniJev: hybrid Qwen3.5-4B backbone + option tokens + a branch-isolated head"""

    model_type = 'omnijev'
    packing_attn_impls = ()
    head_cls = OmniJevHead
    models = ['AI-ModelScope/OmniJev']
    template = 'omnijev'
    architectures = ()
    requires = ['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord']
    tags = ['vision', 'decision']

    def process_tokenizer(self, processor):
        processor = super().process_tokenizer(processor)
        # The encoding tokenizer must know the option markers as atomic special tokens or they BPE-split and
        # the open/close spans desync; process_tokenizer gets the built processor, so reach its .tokenizer.
        processor.tokenizer.add_special_tokens({'additional_special_tokens': [OPT_OPEN, OPT_CLOSE]})
        return processor

    @staticmethod
    def _prepare_option_tokens(model, processor, model_dir: str) -> None:
        saved_ids = getattr(model.config, 'omnijev_option_token_ids', None)
        if saved_ids is not None:
            tokenizer = processor.tokenizer
            tokens = [OPT_OPEN, OPT_CLOSE]
            vocab = tokenizer.get_vocab()
            actual_ids = [vocab.get(token) for token in tokens]
            vocab_size = model.get_input_embeddings().weight.shape[0]
            if (not isinstance(saved_ids, list) or len(saved_ids) != 2 or actual_ids != saved_ids
                    or any(type(idx) is not int or not 0 <= idx < vocab_size for idx in saved_ids)
                    or saved_ids[0] == saved_ids[1] or any(
                        tokenizer(token, add_special_tokens=False)['input_ids'] != [idx]
                        for token, idx in zip(tokens, saved_ids))):
                raise ValueError('OmniJev checkpoint option-token IDs do not match its tokenizer and embeddings.')
            return
        emb_path = OmniJevHead._locate(model_dir, 'new_tok_emb.pt', 'OMNIJEV_NEW_TOK_EMB')
        if emb_path is None:
            raise FileNotFoundError(
                f'OmniJev new_tok_emb.pt not found under {model_dir!r}. The option-token embeddings are '
                'not in the LoRA adapter (modules_to_save=None), so they must be restored from '
                'new_tok_emb.pt; set OMNIJEV_NEW_TOK_EMB to its path (it ships beside head.pt in the '
                'AI-ModelScope/OmniJev adapter dir).')
        model.config.omnijev_option_token_ids = add_option_tokens(model, processor, emb_path)

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        model = Qwen3_5Loader.build_model(self, model_dir, config, processor, **kwargs)
        if not is_hybrid(model):
            raise ValueError('OmniJev requires the hybrid (gated-deltanet linear-attention) Qwen3.5-4B backbone: on a '
                             'linear-attention model a block-diagonal mask cannot isolate options, so the branch '
                             'forward is mandatory. The loaded base reports no linear-attention layers '
                             '(config.text_config.layer_types); point --model at the OmniJev base checkpoint.')
        self._prepare_option_tokens(model, processor, model_dir)
        tokenizer = processor.tokenizer
        self._omnijev_open_ids = tokenizer(OPT_OPEN, add_special_tokens=False)['input_ids']
        self._omnijev_close_ids = tokenizer(OPT_CLOSE, add_special_tokens=False)['input_ids']
        self._omnijev_tokenizer = tokenizer
        head = self.build_head(model, model_dir, config, processor)
        self._attach_and_load(model, head, model_dir)
        return model

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        # The branch forward trains the head jointly with the adapter, so it must stay trainable
        # regardless of any later freeze sweep.
        for p in head.parameters():
            p.requires_grad_(True)
        head = self._match_head_dtype_device(model, head)
        model.scoring_head = head
        open_ids = getattr(self, '_omnijev_open_ids', None)
        close_ids = getattr(self, '_omnijev_close_ids', None)
        tokenizer = getattr(self, '_omnijev_tokenizer', None)
        if not open_ids or not close_ids or tokenizer is None:
            raise RuntimeError('OmniJevLoader.attach_scoring_head needs the option tokens registered first; go '
                               'through build_model (which runs add_option_tokens), not attach_scoring_head directly.')
        self._attach_task_forward(
            model,
            self._omnijev_branch_forward,
            {
                'head': head,
                'origin_forward': get_original_forward(model),
                'backbone_model': model,
                'tokenizer': tokenizer,
                'open_ids': open_ids,
                'close_ids': close_ids,
            },
        )

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        raise NotImplementedError(
            f'{cls.__name__} runs a load-time custom forward (option branch isolation over a shared '
            'HF KV cache) with no megatron equivalent; use the transformers backend for this family.')

    def task_head_loader(self) -> Tuple[str, str]:
        # Driver-side twin of build_task_head's raise: fail at build time, before Ray starts.
        self.build_task_head('', None, None)

    @staticmethod
    def _omnijev_branch_forward(  # noqa: C901
            self, *args, head, origin_forward, backbone_model, tokenizer, open_ids, close_ids, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        kwargs.pop('labels', None)
        if meta is None:
            raise ValueError('OmniJev branch forward requires decision_meta from OmniJevTemplate._encode.')
        input_ids = kwargs.get('input_ids')
        if input_ids is None:
            raise ValueError(
                'OmniJev branch forward requires input_ids; OmniJevTemplate._post_encode must NOT convert the '
                'batch to inputs_embeds (the branch re-runs the backbone on the real token ids + pixels).')
        attention_mask = kwargs.get('attention_mask')
        pixel_values = kwargs.get('pixel_values')
        image_grid_thw = kwargs.get('image_grid_thw')
        mm_token_type_ids = kwargs.get('mm_token_type_ids')
        dev = input_ids.device
        B, T = input_ids.shape[0], input_ids.shape[1]
        left_padding = bool(meta.get('left_padding', False))
        seq_lens = meta.get('seq_lens')
        counts = [int(c) for c in meta['counts']]
        option_markers = meta['option_markers']
        mm_counts = meta.get('mm_counts') or [{'image': 0, 'video': 0}] * B
        lm_head = backbone_model.get_output_embeddings()
        rope_owner = find_rope_owner(backbone_model)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        img_off = 0
        patch_off = 0
        q_cursor = 0
        per_question_features = []
        for r in range(B):
            if attention_mask is not None:
                sl = int(attention_mask[r].sum())
            elif seq_lens is not None:
                sl = int(seq_lens[r])
            else:
                sl = T
            if left_padding:
                real_ids = input_ids[r, T - sl:]
                real_mm = mm_token_type_ids[r, T - sl:] if mm_token_type_ids is not None else None
            else:
                real_ids = input_ids[r, :sl]
                real_mm = mm_token_type_ids[r, :sl] if mm_token_type_ids is not None else None
            enc = {'input_ids': real_ids[None]}
            n_img = int(mm_counts[r].get('image', 0))
            if image_grid_thw is not None and n_img > 0:
                grid_r = image_grid_thw[img_off:img_off + n_img]
                n_patch = int(grid_r.prod(-1).sum())
                if pixel_values is not None:
                    enc['pixel_values'] = pixel_values[patch_off:patch_off + n_patch]
                enc['image_grid_thw'] = grid_r
                img_off += n_img
                patch_off += n_patch
            if real_mm is not None:
                enc['mm_token_type_ids'] = real_mm[None]

            nq = counts[r]
            real_list = real_ids.tolist()
            per_q_spans = []
            for qi in range(nq):
                markers = option_markers[q_cursor + qi]
                opens = [int(o) for o, _ in markers]
                closes = [int(c) for _, c in markers]
                per_q_spans.append((opens, closes))
            L_use = max(1, min(opens[0] - 1 for opens, _ in per_q_spans))
            penc = prefix_inputs(enc, L_use)
            ppos = rope_positions(rope_owner, penc)
            qrows = [rows_from_ids(real_list, L_use, opens, closes, k=len(opens)) for opens, closes in per_q_spans]
            with grad_ckpt_disabled(backbone_model):
                outs = branch_questions(
                    origin_forward,
                    penc,
                    qrows,
                    dev,
                    open_ids,
                    close_ids,
                    lm_head=lm_head,
                    prefix_pos=ppos,
                    pad_id=pad_id,
                )
            per_question_features.extend(outs)
            q_cursor += nq

        return head.forward_features(per_question_features, meta)


@register_model
class KevLoader(ScoringLoader, Qwen3_5Loader):
    """Kev: hybrid Qwen3.5-Base text backbone + a pointer head."""

    model_type = 'kev'
    head_cls = KevPointerHead
    models = ['jaredpalmer/kev-0.8b', 'jaredpalmer/kev-4b', 'jaredpalmer/kev-9b']
    template = 'kev'
    architectures = ()
    # Text-only Base checkpoints: not a vision family.
    is_multimodal = False
    requires = ['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord']
    tags = ['decision']

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        # Adapter-only footgun: a kev repo passed directly to --model has no config.json / base weights.
        if not os.path.isfile(os.path.join(model_dir, 'config.json')):
            raise ValueError(f'{model_dir!r} is an adapter-only Kev checkpoint (no config.json, no base weights). Use '
                             '--model Qwen/Qwen3.5-{0.8,4,9}B-Base --model_type kev --adapters <kev adapter dir>, and '
                             'export KEV_HEAD=<adapter dir>/head.pt (see examples/train/decision/kev.sh).')
        model = Qwen3_5Loader.build_model(self, model_dir, config, processor, **kwargs)
        # Fail on a non-hybrid backbone BEFORE the head is attached, not after.
        if not is_hybrid(model):
            raise ValueError('Kev requires the hybrid (gated-deltanet linear-attention) Qwen3.5 backbone '
                             '(config.text_config.layer_types); point --model at a Qwen3.5-*-Base '
                             'checkpoint.')
        mapping = {r'^layers\.(?=\d)': r'model.language_model.layers.'}
        mapping.update(getattr(model, '_checkpoint_conversion_mapping', None) or {})
        model._checkpoint_conversion_mapping = mapping
        head = self.build_head(model, model_dir, config, processor)
        self._attach_and_load(model, head, model_dir)
        return model

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        head = self._match_head_dtype_device(model, head)
        model.scoring_head = head
        self._attach_task_forward(
            model,
            self._kev_forward,
            {
                'head': head,
                'origin_forward': get_original_forward(model),
                'backbone_model': model
            },
        )

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        raise NotImplementedError(
            f'{cls.__name__} runs a load-time custom forward (option branch isolation over a shared '
            'HF KV cache) with no megatron equivalent; use the transformers backend for this family.')

    def task_head_loader(self) -> Tuple[str, str]:
        # Driver-side twin of build_task_head's raise: fail at build time, before Ray starts.
        self.build_task_head('', None, None)

    @classmethod
    def validate_packing_config(cls, model_config, template_config, dataset_config) -> None:
        if kev_branch_enabled():
            raise ValueError('Kev branch mode (KEV_BRANCH=1) is incompatible with packing / padding_free; '
                             'disable KEV_BRANCH (set KEV_BRANCH=0) or disable packing / padding_free.')

    @staticmethod
    def _kev_forward(self, *args, head: ScoringHead, origin_forward, backbone_model, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError('Decision forward requires decision_meta from KevTemplate._encode '
                             '(kinds / n_options / decide_idx / opt_idx); got none.')
        kwargs.pop('labels', None)
        kwargs['return_dict'] = True
        if kev_branch_enabled():
            if meta.get('packed_lengths') is not None:
                raise ValueError(
                    'Kev branch mode (KEV_BRANCH=1) is incompatible with packing / padding_free '
                    '(got packed_lengths in decision_meta); disable KEV_BRANCH or disable packing / padding_free.')
            out = kev_forward_branch(origin_forward, head, backbone_model, kwargs, meta)
            if out is not None:
                return out
        kwargs['output_hidden_states'] = True
        output = origin_forward(*args, **kwargs)
        hidden_states = output.hidden_states[-1]
        return head(hidden_states, None, meta)


def noncausal_full_attention_mask(
    padding_mask: torch.Tensor,
    seq_len: int,
    device_type: Optional[str] = None,
    flash_attention: bool = False,
):
    """2D padding mask -> the per-layer `full_attention` mask.

    For NPU SDPA the query axis is materialised into `[B, 1, S, S]` (Ascend FlashAttention rejects the
    broadcastable `[B, 1, 1, S]` view). With HF FlashAttention the plain `[B, S]` padding mask must
    pass through: `_upad_input` requires `[B, S]` and cannot derive cu_seqlens from a 4-D mask.
    """
    if flash_attention:
        return padding_mask
    device_type = device_type or padding_mask.device.type
    full_mask = padding_mask[:, None, None, :].bool()
    if device_type == 'npu':
        full_mask = full_mask.expand(-1, -1, seq_len, -1).contiguous()
    return full_mask


def _require_packed_attention(kwargs, attn_impl):
    # A direct collator call bypasses twinkle's GDN preparation. Never run a pack as one sequence.
    required = ('cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k')
    if any(kwargs.get(key) is None for key in required):
        raise ValueError('Packed decision forward requires cu_seq_lens_q/k and max_length_q/k from twinkle.')
    if not is_flash_attention_implementation(attn_impl):
        raise ValueError('Packed decision forward requires FlashAttention with variable-length support.')


def enable_noncausal_full_attention(language_model) -> None:
    """Bidirectional full attention, causal gated-deltanet: full-attention layers attend over the
    non-padding tokens in both directions while linear-attention layers stay causal. Installed as a
    forward pre-hook converting the 2D padding mask into the per-layer-type mask mapping Qwen3.5 accepts."""
    from transformers.masking_utils import create_recurrent_attention_mask

    # FlashAttention reads the direction from is_causal for both padded and variable-length inputs.
    attn_impl = language_model.config._attn_implementation
    flash_attention = is_flash_attention_implementation(attn_impl)
    if flash_attention:
        for layer in language_model.layers:
            attention = getattr(layer, 'self_attn', None)
            if getattr(attention, 'is_causal', None) is not None:
                attention.is_causal = False

    def mask_inputs(module, args, kwargs):
        if any(kwargs.get(key) is not None for key in ('past_key_values', 'cache')) or kwargs.get('use_cache'):
            raise ValueError('Noncausal decision forward does not support a KV cache.')
        attention_mask = kwargs.get('attention_mask')
        if isinstance(attention_mask, dict):
            return args, kwargs
        if kwargs.get('cu_seq_lens_q') is not None:
            # A 2D mask would trigger unpadding and collapse the pack into a single sequence.
            # FlashAttention and twinkle's causal GatedDeltaNet consume the same explicit boundaries.
            _require_packed_attention(kwargs, attn_impl)
            kwargs['attention_mask'] = {'full_attention': None, 'linear_attention': None}
            return args, kwargs
        embeddings = kwargs.get('inputs_embeds')
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs['input_ids'])
        if attention_mask is None:
            attention_mask = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        kwargs['attention_mask'] = {
            'full_attention':
            noncausal_full_attention_mask(
                attention_mask,
                embeddings.shape[1],
                embeddings.device.type,
                flash_attention=flash_attention,
            ),
            'linear_attention':
            create_recurrent_attention_mask(
                config=module.config, inputs_embeds=embeddings, attention_mask=attention_mask),
        }
        return args, kwargs

    language_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)


@register_model
class Thx02Loader(ScoringLoader, Qwen3_5Loader):
    """THX-02: a Qwen3.5 hybrid backbone (vision + gated-deltanet/full attention) with noncausal full
    attention and an inline readout head. The repo's top-level `config.json` is THX-02's own
    (`model_type: thx02`) and carries the backbone configuration under `backbone_config`; the backbone
    weights (`model.safetensors`) are stored without the `model.` prefix and without an lm_head."""

    model_type = 'thx02'
    head_cls = Thx02ReadoutHead
    models = [('HAL-X/THX-02', 'HAL-X-AI/THX-02')]
    template = 'thx02'
    architectures = ('THXDecisionModel', )
    requires = ['transformers>=5.13.0', 'qwen_vl_utils>=0.0.14']
    tags = ['vision', 'decision']

    def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
        config_file = os.path.join(model_dir, 'config.json')
        with open(config_file, 'r') as f:
            top = json.load(f)
        if top.get('model_type') != 'thx02' or 'backbone_config' not in top:
            raise ValueError(f'{model_dir!r} is not a THX-02 checkpoint: its config.json must declare '
                             '`model_type: thx02` with the Qwen3.5 backbone under `backbone_config`. '
                             'thx02 has no build-on-vanilla-backbone flow (unlike kev); point --model at '
                             'the THX-02 repo or a THX-02-format directory.')
        from transformers import Qwen3_5Config

        return Qwen3_5Config(**top['backbone_config'])

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        processor = super().build_processor(model_dir, config, **kwargs)
        decision_config = load_thx02_decision_config(model_dir)
        # Preserve the effective processor settings (including an environment override)
        # in full checkpoints, which do not carry the factory decision_config.json.
        config.thx02_decision_config = decision_config
        processor.thx02_codes = list(decision_config['codes'])
        max_pixels = int(decision_config.get('max_pixels') or 262144)
        processor.image_processor.size = {'shortest_edge': 65536, 'longest_edge': max_pixels}
        return processor

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        model = Qwen3_5Loader.build_model(self, model_dir, config, processor, **kwargs)
        enable_noncausal_full_attention(model.model.language_model)
        lm_head, embeddings = model.get_output_embeddings(), model.get_input_embeddings()
        if lm_head is not None and lm_head.weight.data_ptr() != embeddings.weight.data_ptr():
            lm_head.weight.requires_grad_(False)
        head = self.build_head(model, model_dir, config, processor)
        self._attach_and_load(model, head, model_dir)
        return model

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        # Both families read the normalized backbone states directly, bypassing lm_head.
        head = self._match_head_dtype_device(model, head)
        model.scoring_head = head
        self._attach_task_forward(model, self._readout_forward, {'head': head})

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        raise NotImplementedError(f'{cls.__name__} runs a load-time custom forward (direct backbone readout past the '
                                  'top-level lm_head, plus noncausal attention pre-hooks) with no megatron equivalent; '
                                  'use the transformers backend for this family.')

    def task_head_loader(self) -> Tuple[str, str]:
        # Driver-side twin of build_task_head's raise: fail at build time, before Ray starts.
        self.build_task_head('', None, None)

    @staticmethod
    def _readout_forward(self, *args, head: ScoringHead, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError(f'{head.head_type} forward requires decision_meta.')
        if meta.get('packed_lengths') is not None:
            _require_packed_attention(kwargs, self.config._attn_implementation)
        for key in ('labels', 'logits_to_keep', 'output_hidden_states', 'return_dict', 'text_position_ids'):
            kwargs.pop(key, None)
        kwargs['use_cache'] = False
        output = self.model(*args, **kwargs)
        return head(output.last_hidden_state, None, meta)


def _require_h2o_two_way_support() -> None:
    """Two-way needs Qwen3.5's per-layer mask mapping"""
    try:
        from transformers.masking_utils import create_recurrent_attention_mask  # noqa: F401
    except ImportError as exc:
        import transformers

        raise RuntimeError('H2O runs bidirectional full attention by default (serve_config.json two_way.default), '
                           f'which requires transformers>=5.13.0; installed {transformers.__version__}. '
                           'transformers<5.13 has no create_recurrent_attention_mask and its Qwen3.5 forward does not '
                           'accept the {full_attention, linear_attention} mask mapping. Upgrade transformers or set '
                           'H2O_TWO_WAY=0 to run the one-way path.') from exc


@register_model
class H2OLoader(Thx02Loader):
    """H2O-4B: Qwen3.5 hybrid backbone + a FIXED 255-row readout loaded from `label_rows.safetensors`.

    One question per sequence, read at the final prompt token (`Answer:` prefill). The released weights
    already contain H2O's LoRA, so the checkpoint is loaded as a plain model (never via `--adapters`).

    Attention mode follows `serve_config.json` (`two_way.default = bidirectional`) and can be overridden
    with `H2O_TWO_WAY=1/0`; the per-kind temperatures are read from the matching calibration block.
    """

    model_type = 'h2o'
    head_cls = H2OReadoutHead
    models = [('h2oai/h2o-lightning-4b', 'h2oai/h2o-lightning-4b')]
    template = 'h2o'
    architectures = ()
    requires = ['transformers>=5.13.0', 'qwen_vl_utils>=0.0.14']
    tags = ['vision', 'decision']

    def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
        return Qwen3_5Loader.build_config(self, model_dir, **kwargs)

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        processor = Qwen3_5Loader.build_processor(self, model_dir, config, **kwargs)
        processor.h2o_labels = load_h2o_labels(model_dir)
        return processor

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        model = Qwen3_5Loader.build_model(self, model_dir, config, processor, **kwargs)
        if resolve_h2o_two_way(model_dir):
            _require_h2o_two_way_support()
            language_model = getattr(model.model, 'language_model', None) or model.model
            enable_noncausal_full_attention(language_model)
        lm_head, embeddings = model.get_output_embeddings(), model.get_input_embeddings()
        if lm_head is not None and embeddings is not None and lm_head.weight.data_ptr() != embeddings.weight.data_ptr():
            lm_head.weight.requires_grad_(False)
        head = self.build_head(model, model_dir, config, processor)
        self._attach_and_load(model, head, model_dir)
        return model


_D3_TRANSFORMERS_REQUIREMENT = 'transformers>=5.13.1'

_QWEN3_5_KEEP_IN_FP32_MODULES = ('linear_attn.A_log', 'linear_attn.norm.weight')

_QWEN3_5_KEEP_IN_FP32_MODULES_LOCK = RLock()


def _get_qwen3_5_keep_in_fp32_modules(model_dir: str, config: PretrainedConfig, model_kwargs=None) -> Tuple[str, ...]:
    """The linear-attention modules the release checkpoint stores in FP32 (headers-only check).

    Ported from the v4 loader: the release backbone must reload its `linear_attn.A_log` /
    `linear_attn.norm.weight` tensors in FP32 or the gated-deltanet recurrences drift.
    """
    from safetensors import safe_open
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

    model_kwargs = model_kwargs or {}
    explicit_filename = getattr(config, 'transformers_weights', None)
    if any(model_kwargs.get(name) is not None
           for name in ('state_dict', 'gguf_file',
                        'key_mapping')) or (explicit_filename is None and model_kwargs.get('use_safetensors') is False):
        return ()

    text_config = getattr(config, 'text_config', config)
    layer_types = getattr(text_config, 'layer_types', None)
    if not isinstance(layer_types, (list, tuple)):
        return ()
    num_linear_attention_layers = sum(layer_type == 'linear_attention' for layer_type in layer_types)
    if num_linear_attention_layers == 0:
        return ()

    checkpoint_dir = os.path.abspath(os.path.join(model_dir, model_kwargs.get('subfolder') or ''))
    variant = model_kwargs.get('variant')

    def add_variant(filename: str) -> str:
        if variant is None:
            return filename
        path, extension = filename.rsplit('.', 1)
        return f'{path}.{variant}.{extension}'

    index_path = None
    checkpoint_path = None
    if explicit_filename is not None:
        if not isinstance(explicit_filename, str):
            return ()
        archive_path = os.path.abspath(os.path.join(checkpoint_dir, explicit_filename))
        try:
            contained = os.path.commonpath([checkpoint_dir, archive_path]) == checkpoint_dir
        except ValueError:
            contained = False
        if not contained:
            return ()
        if explicit_filename.endswith('.safetensors.index.json'):
            index_path = archive_path
        elif explicit_filename.endswith('.safetensors'):
            checkpoint_path = archive_path
        else:
            return ()
    else:
        checkpoint_path = os.path.join(checkpoint_dir, add_variant(SAFE_WEIGHTS_NAME))
        index_path = os.path.join(checkpoint_dir, add_variant(SAFE_WEIGHTS_INDEX_NAME))
    target_dtypes = {name: [] for name in _QWEN3_5_KEEP_IN_FP32_MODULES}

    try:
        if checkpoint_path is not None and os.path.isfile(checkpoint_path):
            with safe_open(checkpoint_path, framework='pt', device='cpu') as tensors:
                for key in tensors.keys():
                    for name in _QWEN3_5_KEEP_IN_FP32_MODULES:
                        if key.endswith(name):
                            target_dtypes[name].append(tensors.get_slice(key).get_dtype())
                            break
        elif index_path is not None and os.path.isfile(index_path):
            with open(index_path, 'r', encoding='utf-8') as f:
                weight_map = json.load(f)['weight_map']
            targets_by_shard = {}
            for key, shard in weight_map.items():
                for name in _QWEN3_5_KEEP_IN_FP32_MODULES:
                    if key.endswith(name):
                        targets_by_shard.setdefault(shard, []).append((name, key))
                        break
            for shard, targets in targets_by_shard.items():
                shard_path = os.path.abspath(os.path.join(checkpoint_dir, shard))
                if os.path.commonpath([checkpoint_dir, shard_path]) != checkpoint_dir:
                    raise ValueError(f'Checkpoint shard must stay inside the model directory: {shard}')
                with safe_open(shard_path, framework='pt', device='cpu') as tensors:
                    for name, key in targets:
                        target_dtypes[name].append(tensors.get_slice(key).get_dtype())
        else:
            return ()
    except Exception as error:
        logger.debug('Unable to inspect Qwen3.5 checkpoint dtypes in %s: %s', checkpoint_dir, error)
        return ()

    return tuple(name for name, dtypes in target_dtypes.items()
                 if len(dtypes) == num_linear_attention_layers and set(dtypes) == {'F32'})


@contextmanager
def _patch_qwen3_5_keep_in_fp32_modules(model_cls: Type[PreTrainedModel], keep_in_fp32_modules: Tuple[str, ...]):
    """Scope a strict `keep_in_fp32_modules` onto the model class for one from_pretrained call."""
    attr_name = '_keep_in_fp32_modules_strict'
    with _QWEN3_5_KEEP_IN_FP32_MODULES_LOCK:
        if not keep_in_fp32_modules:
            yield
            return
        had_local_attr = attr_name in model_cls.__dict__
        original_value = model_cls.__dict__.get(attr_name)
        existing_modules = list(getattr(model_cls, attr_name, None) or [])
        setattr(model_cls, attr_name,
                existing_modules + [name for name in keep_in_fp32_modules if name not in existing_modules])
        try:
            yield
        finally:
            if had_local_attr:
                setattr(model_cls, attr_name, original_value)
            else:
                delattr(model_cls, attr_name)


@register_model
class D3Loader(ScoringLoader, Qwen3_5Loader):
    """D3 flash: the native Qwen3.5 release backbone plus a FIXED 255 x hidden FP32 readout
    (`readout.safetensors`), projected from the last token under left padding and bidirectional
    full attention. Text only; `decision_config.json` pins the 255 answer codes.
    """

    model_type = 'd3'
    head_cls = D3ReadoutHead
    models = [('vllm-sr/d3-flash', 'vllm-sr/d3-flash')]
    template = 'd3'
    architectures = ()
    # A decision family is a behaviour variant of its backbone: reachable by id match or explicit
    # `--model_type` only; architecture reverse lookup must keep landing on the base family (qwen3_5).
    is_multimodal = False
    requires = [_D3_TRANSFORMERS_REQUIREMENT]
    # D3 supplies a noncausal mask for padded SDPA and explicit boundaries for packed FlashAttention.
    unsupported_attn_dtypes = ()
    tags = ['decision']

    # Release shapes from validate_d3_weights; None for a saved-meta checkpoint.
    # Re-derived in build_model: build_config runs driver-side, build_model actor-side.
    _d3_shapes: dict | None = None

    def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
        from transformers.utils.versions import require_version

        require_version(_D3_TRANSFORMERS_REQUIREMENT)
        if self.model_info.task_type != 'decision':
            raise ValueError('D3 requires task_type=decision.')
        if self.model_info.quant_method:
            raise ValueError('D3 quantization is not supported.')
        if self.model_info.rope_scaling:
            raise ValueError('D3 does not support changing release weights or RoPE configuration.')
        config = super().build_config(model_dir, **kwargs)
        if getattr(config, 'quantization_config', None):
            raise ValueError('D3 quantized backbones are not supported.')
        saved_meta = D3ReadoutHead._read_saved_meta(model_dir)
        if saved_meta is None:
            if config.model_type != 'qwen3_5' or config.architectures != ['Qwen3_5Model']:
                raise ValueError('D3 requires the native Qwen3_5Model release backbone.')
            load_d3_config(model_dir)
            self._d3_shapes = validate_d3_weights(model_dir, config.text_config.hidden_size)
        config.use_cache = config.text_config.use_cache = False
        # Reuse the release embeddings for the generation wrapper's unused vocabulary head.
        config.tie_word_embeddings = config.text_config.tie_word_embeddings = True
        # Do not propagate the inference-only AutoModel mapping into saved training artifacts.
        if hasattr(config, 'auto_map'):
            del config.auto_map
        return config

    @classmethod
    def postprocess_load_config(cls, config, *, torch_dtype=None, attn_impl=None, trust_remote_code=False) -> None:
        if attn_impl not in (None, 'sdpa') and not is_flash_attention_implementation(attn_impl):
            raise ValueError('D3 requires SDPA or FlashAttention.')
        super().postprocess_load_config(
            config, torch_dtype=torch_dtype, attn_impl=attn_impl or 'sdpa', trust_remote_code=trust_remote_code)

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        # Text-only family: ModelLoader.build_processor resolves AutoTokenizer for a checkpoint
        # without a (pre)processor config, skipping the Qwen3.5 chain's qwen_vl_utils setup.
        processor = ModelLoader.build_processor(self, model_dir, config, **kwargs)
        tokenizer = _tokenizer_of(processor)
        tokenizer.padding_side = 'left'
        if os.path.isfile(os.path.join(model_dir, 'decision_config.json')):
            d3_config = load_d3_config(model_dir, tokenizer)
        else:
            saved_meta = D3ReadoutHead._read_saved_meta(model_dir)
            if saved_meta is None:
                raise FileNotFoundError(f'D3 decision metadata not found under {model_dir!r}.')
            d3_config = saved_meta['decision_config']
        # The template reads the OUTER processor, which covers both layouts: a multimodal release
        # yields a Qwen3VLProcessor wrapper, a pure-tokenizer layout yields the tokenizer itself.
        processor.d3_config = d3_config
        return processor

    def process_tokenizer(self, processor):
        # Text-only family: the Qwen3.5 chain's process_tokenizer patches qwen_vl_utils, which
        # D3 does not require; keep only the base tokenizer compat.
        return ModelLoader.process_tokenizer(self, processor)

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        from transformers import Qwen3_5PreTrainedModel

        keep = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, kwargs)
        with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5PreTrainedModel, keep):
            model = Qwen3_5Loader.build_model(self, model_dir, config, processor, **kwargs)
        if self._d3_shapes is None and D3ReadoutHead._read_saved_meta(model_dir) is None:
            # The worker process may not have run build_config; re-derive the release shapes here.
            self._d3_shapes = validate_d3_weights(model_dir, config.text_config.hidden_size)
        if self._d3_shapes is not None:
            expected = {name: list(tensor.shape) for name, tensor in model.model.state_dict().items()}
            if self._d3_shapes != expected:
                missing = sorted(set(expected) - set(self._d3_shapes))
                extra = sorted(set(self._d3_shapes) - set(expected))
                wrong = [
                    name for name in expected.keys() & self._d3_shapes.keys() if expected[name] != self._d3_shapes[name]
                ]
                raise ValueError(f'D3 native backbone tensors differ: missing={missing}, extra={extra}, shape={wrong}.')
        language_model = model.model.language_model
        enable_noncausal_full_attention(language_model)
        head = self.build_head(model, model_dir, config, processor)
        self._attach_and_load(model, head, model_dir)
        return model

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        # D3's dispatcher calls the text backbone directly (no lm_head), so the readout is a
        # task_forward, not a task_head; the mount follows the decision spec's dual-name convention.
        super().attach_scoring_head(model, head)
        self._attach_task_forward(model, self._d3_forward, {'head': head})

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        raise NotImplementedError(f'{cls.__name__} runs a load-time custom forward (direct text-backbone readout past '
                                  'the lm_head, plus noncausal attention pre-hooks) with no megatron equivalent; '
                                  'use the transformers backend for this family.')

    def task_head_loader(self) -> Tuple[str, str]:
        # Driver-side twin of build_task_head's raise: fail at build time, before Ray starts.
        self.build_task_head('', None, None)

    @staticmethod
    def _d3_forward(self, *args, head: ScoringHead, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError('D3 forward requires decision_meta from D3Template.')
        if args:
            raise ValueError('D3 forward requires named text inputs.')
        for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw'):
            if kwargs.pop(key, None) is not None:
                raise ValueError('D3 currently supports text only.')
        if kwargs.pop('past_key_values', None) is not None or kwargs.pop('use_cache', False):
            raise ValueError('D3 does not support a KV cache.')
        return_dict = kwargs.pop('return_dict', None)
        if return_dict is False:
            raise ValueError('D3 forward always returns ScoringOutput; return_dict=False is not supported.')
        for key in ('labels', 'logits_to_keep', 'num_items_in_batch', 'output_hidden_states', 'text_position_ids',
                    'mm_token_type_ids'):
            kwargs.pop(key, None)
        if meta.get('packed_lengths') is not None:
            _require_packed_attention(kwargs, self.config._attn_implementation)
        else:
            # The release counts left padding in positions; the shared training collator does not.
            inputs = kwargs.get('input_ids')
            if inputs is None:
                inputs = kwargs['inputs_embeds']
            batch, width = inputs.shape[:2]
            kwargs['position_ids'] = torch.arange(width, device=inputs.device).expand(batch, -1)
        language_model = getattr(self.model, 'language_model', None) or self.model
        output = language_model(**kwargs, use_cache=False, return_dict=True)
        return head(output.last_hidden_state, None, meta)


@register_model
class StartLuxLoader(ScoringLoader, Qwen3_5Loader):
    """StartLux: Qwen3.5 backbone + a letter head that needs the tokenizer at build time."""

    model_type = 'startlux'
    head_cls = StartLuxLetterHead
    models = [
        ('StartLuxAI/StartLux-Decision-v1.1-4B-AutoThink', 'startlux-models/StartLux-Decision-v1.1-4B-AutoThink'),
        ('StartLuxAI/StartLux-Decision-v1.1-9B-AutoThink', 'startlux-models/StartLux-Decision-v1.1-9B-AutoThink'),
        ('StartLuxAI/StartLux-Decision-v1.1-27B-AutoThink', 'startlux-models/StartLux-Decision-v1.1-27B-AutoThink'),
    ]
    template = 'startlux'
    architectures = ()
    requires = ['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord']
    tags = ['vision', 'decision']

    def build_head(self, model: PreTrainedModel, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        return self.head_cls.from_pretrained(model_dir, model=model, config=config, tokenizer=_tokenizer_of(processor))

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        return cls.head_cls.from_pretrained(model_dir, config=config, tokenizer=_tokenizer_of(processor))

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        super().attach_scoring_head(model, head)
        self._attach_task_forward(model, self._startlux_forward, {'origin_forward': get_original_forward(model)})

    @staticmethod
    def _startlux_forward(self, *args, origin_forward, decision_head=None, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            return origin_forward(*args, **kwargs)

        for key in ('labels', 'logits_to_keep', 'num_items_in_batch', 'text_position_ids'):
            kwargs.pop(key, None)
        kwargs.update(use_cache=False, output_hidden_states=False, return_dict=True)
        packed = meta.get('packed_lengths') is not None
        if packed:
            _require_packed_attention(kwargs, self.config._attn_implementation)
        inputs = args[0] if args else kwargs.get('input_ids')
        if inputs is None:
            inputs = kwargs['inputs_embeds']
        batch, width = inputs.shape[:2]
        head = self.scoring_head if decision_head is None else decision_head
        rows, cols = head._readout_positions(meta['record_index'], meta, width, inputs.device, batch_size=batch)
        if packed:
            logits = origin_forward(*args, **kwargs, logits_to_keep=cols).logits[0]
        elif meta.get('left_padding'):
            logits = origin_forward(*args, **kwargs, logits_to_keep=1).logits[rows, 0]
        else:
            # Transformers 5.13 shares logits_to_keep across rows. Right padding needs a different column per row.
            hidden = self.model(*args, **kwargs).last_hidden_state
            logits = self.lm_head(hidden[rows, cols])
        return head.forward_readout(logits, meta)


@register_model
class StartLuxInstantLoader(StartLuxLoader):
    model_type = 'startlux_instant'
    head_cls = StartLuxInstantHead
    models = [(f'StartLuxAI/StartLux-Decision-v1.1-{size}-Instant',
               f'startlux-models/StartLux-Decision-v1.1-{size}-Instant') for size in ('0.8B', '2B', '4B', '9B', '27B')]
    requires = ['transformers>=5.13.0', 'qwen_vl_utils>=0.0.14', 'decord']

    def process_config(self, config: PretrainedConfig) -> PretrainedConfig:
        from transformers.utils.versions import require_version

        require_version(self.requires[0], 'StartLux Instant requires Qwen3.5 per-layer attention masks.')
        return super().process_config(config)

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        raise NotImplementedError('StartLux Instant requires bidirectional full attention, which is unsupported '
                                  'on Megatron. Use --mode local --backend hf.')

    def task_head_loader(self) -> Tuple[str, str]:
        self.build_task_head('', None, None)

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        super().attach_scoring_head(model, head)
        language_model = model.model.language_model
        model.config.use_cache = language_model.config.use_cache = False
        enable_noncausal_full_attention(language_model)


@register_model
class GenericDecisionLoader(ScoringLoader):
    """Any causal-LM backbone + a verbalizer head sized from its tokenizer"""

    model_type = 'generic_decision'
    head_cls = JevVerbalizerHead
    models = ()
    template = 'generic_decision'
    architectures = ()
    model_cls = 'transformers:AutoModelForCausalLM'
    tags = ['decision']

    def build_head(self, model: PreTrainedModel, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        return self.head_cls.from_tokenizer(_tokenizer_of(processor), config=config)

    @classmethod
    def build_task_head(cls, model_dir: str, config: PretrainedConfig, processor) -> ScoringHead:
        return cls.head_cls.from_tokenizer(_tokenizer_of(processor), config=config)


@register_model
class LayaLoader(ScoringLoader):
    """Laya: a ModernBERT encoder backbone + a classification head, loaded from raw safetensors"""

    model_type = 'laya'
    packing_attn_impls = ()
    head_cls = LayaHead
    models = ['convaiinnovations/laya']
    template = 'laya'
    architectures = ()
    model_cls = 'transformers:AutoModel'
    trust_remote_code = True
    requires = ['transformers>=4.48']
    tags = ['decision', 'bert']

    @staticmethod
    def _resolve_checkpoint(model_dir: str) -> str:
        candidates = [
            os.environ.get('LAYA_CHECKPOINT'),
            model_dir,
            os.path.join(model_dir, 'typed-decisions'),
            os.path.join(model_dir, 'multilingual'),
        ]
        for cand in candidates:
            if cand and (os.path.isfile(os.path.join(cand, 'model.safetensors'))
                         or os.path.isfile(os.path.join(cand, 'model.safetensors.index.json'))):
                return cand
        # Processor-only loads may see a config/tokenizer-only snapshot; encoder/config.json still
        # identifies the layout. Weight-backed candidates above keep priority.
        for cand in candidates:
            if cand and os.path.isfile(os.path.join(cand, 'encoder', 'config.json')):
                return cand
        raise FileNotFoundError(
            f'Laya checkpoint not found under {model_dir!r} (checked the root and the typed-decisions / '
            'multilingual subfolders, plus the LAYA_CHECKPOINT env override). Expected model.safetensors '
            'with encoder.*-prefixed backbone weights (or encoder/config.json for a processor-only load); '
            'see convaiinnovations/laya on ModelScope.')

    @classmethod
    def _is_laya_stub_config(cls, path: str) -> bool:
        try:
            with open(path, 'r') as f:
                raw = json.load(f)
            return str(raw.get('model_type', '')).lower() == 'laya'
        except (json.JSONDecodeError, OSError):
            return False

    def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
        self._apply_trust_remote_code(kwargs)
        from transformers import AutoConfig

        ckpt = self._resolve_checkpoint(model_dir)
        encoder_dir = os.path.join(ckpt, 'encoder')
        if os.path.isfile(os.path.join(encoder_dir, 'config.json')):
            config_dir = encoder_dir
        else:
            root_config = os.path.join(ckpt, 'config.json')
            if not os.path.isfile(root_config) or self._is_laya_stub_config(root_config):
                raise FileNotFoundError(
                    f'Laya encoder config not found: no encoder/config.json under {ckpt!r} and the root '
                    'config.json is the Hub-download stub.')
            config_dir = ckpt
        kwargs.pop('revision', None)  # config_dir is a local subfolder, not a hub id
        config = AutoConfig.from_pretrained(config_dir, **kwargs)
        # Same as ModernBertLoader: disable the ModernBERT reference compile path.
        config.reference_compile = False
        return config

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        self._apply_trust_remote_code(kwargs)
        from transformers import AutoTokenizer

        ckpt = self._resolve_checkpoint(model_dir)
        tok_dir = os.path.join(ckpt, 'tokenizer')
        if not os.path.isfile(os.path.join(tok_dir, 'tokenizer_config.json')):
            tok_dir = ckpt
        return AutoTokenizer.from_pretrained(tok_dir, **kwargs)

    @staticmethod
    def _load_checkpoint_weights(ckpt: str) -> Dict:
        from safetensors.torch import load_file

        index_path = os.path.join(ckpt, 'model.safetensors.index.json')
        weights: Dict = {}
        if os.path.exists(index_path):
            with open(index_path, 'r') as f:
                index = json.load(f)
            for shard in sorted(set(index.get('weight_map', {}).values())):
                weights.update(load_file(os.path.join(ckpt, shard)))
        else:
            weights = load_file(os.path.join(ckpt, 'model.safetensors'))
        if not weights:
            raise ValueError(f'Laya checkpoint {ckpt!r} has no weights.')
        return weights

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        from transformers import AutoModel

        ckpt = self._resolve_checkpoint(model_dir)
        weights = self._load_checkpoint_weights(ckpt)
        factory_layout = any(k.startswith('encoder.') for k in weights)
        if factory_layout:
            enc_sd = {k[len('encoder.'):]: v for k, v in weights.items() if k.startswith('encoder.')}
            head_sd = {
                k: v
                for k, v in weights.items() if not k.startswith('encoder.') and not k.startswith('act_head.')
            }
        else:
            # The attached head is dual-mounted (twinkle HEAD_MODULE_NAMES) and a full checkpoint
            # saves it under whichever mount name its export dedups to, so both are head keys.
            head_prefixes = ('task_head.', 'scoring_head.')
            enc_sd = {k: v for k, v in weights.items() if not k.startswith(head_prefixes)}
            head_sd = {
                k[len(prefix):]: v
                for k, v in weights.items()
                for prefix in head_prefixes if k.startswith(prefix)
            }
        if not enc_sd:
            raise ValueError(f'Laya checkpoint {ckpt!r} carries no backbone weights.')

        model = AutoModel.from_config(config)
        missing, unexpected = model.load_state_dict(enc_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'Laya encoder strict load failed: missing={missing}, unexpected={unexpected}')
        torch_dtype = self.model_info.torch_dtype
        if torch_dtype is not None:
            model = model.to(torch_dtype)

        head = self.build_head(model, ckpt, config, processor)
        if head_sd:
            missing_h, unexpected_h = head.load_state_dict(head_sd, strict=False)
            if unexpected_h or missing_h:
                raise RuntimeError(f'Laya head strict load failed: missing={missing_h}, unexpected={unexpected_h}')
        self._attach_and_load(model, head, model_dir)
        return model
