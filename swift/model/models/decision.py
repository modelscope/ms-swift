# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import re
import torch
from contextlib import contextmanager
from functools import wraps
from transformers import PretrainedConfig, PreTrainedModel
from typing import Any, Dict, Optional

from swift.model.decision_branch import (OPT_CLOSE, OPT_OPEN, add_option_tokens, branch_questions, find_rope_owner,
                                         is_hybrid, kev_branch_enabled, kev_forward_branch, prefix_inputs,
                                         rope_positions, rows_from_ids)
from swift.model.decision_head import (ClefJointSchemaHead, D3ReadoutHead, H2OReadoutHead, JevVerbalizerHead,
                                       KevPointerHead, LayaHead, OmniJevHead, ScoringHead, StartLuxLetterHead,
                                       Thx02ReadoutHead, Thx03MixerHead, load_d3_config, load_h2o_labels,
                                       load_thx02_decision_config, resolve_h2o_two_way, validate_d3_weights)
from swift.model.patcher import get_original_forward, patch_module_forward
from swift.template import TemplateType
from swift.utils import Processor, get_logger
from ..constant import LLMModelType, MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model
from .qwen import Qwen3_5Loader, _get_qwen3_5_keep_in_fp32_modules, _patch_qwen3_5_keep_in_fp32_modules

logger = get_logger()


class ScoringModelLoader(ModelLoader):

    head_cls: Optional[type] = None

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, config, processor, model_kwargs)
        return self._attach_head(model, model_dir, config)

    def _attach_head(self, model: PreTrainedModel, model_dir: str, config: PretrainedConfig) -> PreTrainedModel:
        head = self.build_head(model, model_dir, config)
        self.attach_scoring_head(model, head)
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(model, model_dir)
        return model

    def build_head(self, model: PreTrainedModel, model_dir: str, config: PretrainedConfig) -> ScoringHead:
        if self.head_cls is None:
            raise NotImplementedError('ScoringModelLoader subclasses must set `head_cls` or override `build_head`.')
        return self.head_cls.from_pretrained(model_dir, model=model, config=config)

    def attach_scoring_head(self, model: PreTrainedModel, head: ScoringHead) -> None:
        head = self._match_head_dtype_device(model, head)
        model.scoring_head = head
        if head.needs_output_embeddings:
            head.set_output_embeddings(model.get_output_embeddings())

        origin_forward = get_original_forward(model)
        dispatch = self._forward_dispatch_state(model, head, origin_forward)
        dispatcher = self._scoring_dispatcher

        @wraps(origin_forward.__func__ if hasattr(origin_forward, '__func__') else origin_forward)
        def new_forward(self, *args, **kwargs):
            return dispatcher(self, *args, **dispatch, **kwargs)

        patch_module_forward(model, new_forward)

    def _forward_dispatch_state(self, model: PreTrainedModel, head: ScoringHead, origin_forward) -> Dict[str, Any]:
        return {'head': head, 'origin_forward': origin_forward}

    @staticmethod
    def _scoring_head_forward(self, *args, head: ScoringHead, origin_forward, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError("Decision forward requires decision_meta from the decision template's _encode "
                             '(kinds / n_options / model-specific positions); got none.')
        kwargs.pop('labels', None)
        kwargs['return_dict'] = True
        if head.encoder_backbone:
            output = origin_forward(*args, **kwargs)
            hidden_states = output.last_hidden_state
        else:
            kwargs['output_hidden_states'] = True
            output = origin_forward(*args, **kwargs)
            hidden_states = output.hidden_states[-1]
        lm_logits = output.logits if head.needs_lm_logits else None
        return head(hidden_states, lm_logits, meta)

    # The default forward dispatcher; subclasses point this at their own (staticmethod) forward.
    _scoring_dispatcher = staticmethod(_scoring_head_forward)

    @staticmethod
    def _match_head_dtype_device(model: PreTrainedModel, head: ScoringHead) -> ScoringHead:
        ref_weight = None
        output_embeddings = model.get_output_embeddings()
        if output_embeddings is not None and getattr(output_embeddings, 'weight', None) is not None:
            ref_weight = output_embeddings.weight
        else:
            ref_weight = next((p for p in model.parameters()), None)
        if ref_weight is not None:
            if head.keep_fp32:
                head = head.to(device=ref_weight.device)
            else:
                head = head.to(device=ref_weight.device, dtype=ref_weight.dtype)
        return head


class JevModelLoader(ScoringModelLoader, Qwen3_5Loader):
    head_cls = JevVerbalizerHead

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        if str(getattr(config, 'model_type', '')).lower() == 'qwen3_5_text':
            from transformers import Qwen3_5ForCausalLM, Qwen3_5PreTrainedModel

            from .qwen import (_get_qwen3_5_keep_in_fp32_modules, _patch_qwen3_5_keep_in_fp32_modules,
                               _patch_qwen3_5_linear_attention_sequence_parallel)
            self.auto_model_cls = Qwen3_5ForCausalLM
            _patch_qwen3_5_linear_attention_sequence_parallel()
            keep_in_fp32_modules = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, model_kwargs)
            with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5PreTrainedModel, keep_in_fp32_modules):
                model = ModelLoader.get_model(self, model_dir, config, processor, model_kwargs)
            return self._attach_head(model, model_dir, config)
        if str(getattr(config, 'model_type', '')).lower() == 'qwen3_5_moe':
            from transformers import Qwen3_5MoeForConditionalGeneration, Qwen3_5MoePreTrainedModel

            from .qwen import (Qwen2VLLoader, _get_qwen3_5_keep_in_fp32_modules, _patch_qwen3_5_keep_in_fp32_modules,
                               _patch_qwen3_5_linear_attention_sequence_parallel, _register_qwen3_5_vision_kwargs_hook)
            self.auto_model_cls = self.auto_model_cls or Qwen3_5MoeForConditionalGeneration
            _patch_qwen3_5_linear_attention_sequence_parallel()
            keep_in_fp32_modules = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, model_kwargs)
            with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5MoePreTrainedModel, keep_in_fp32_modules):
                model = Qwen2VLLoader.get_model(self, model_dir, config, processor, model_kwargs)
            _register_qwen3_5_vision_kwargs_hook(model)
            return self._attach_head(model, model_dir, config)
        return super().get_model(model_dir, config, processor, model_kwargs)


register_model(
    ModelMeta(
        MLLMModelType.jev, [
            ModelGroup([
                Model('autotrust/JEV-9B', 'autotrust/JEV-9B'),
                Model('autotrust/JEV-27B', 'autotrust/JEV-27B'),
                Model('autotrust/JEV-27B-VL', 'autotrust/JEV-27B-VL'),
                Model('autotrust/JEV-35B', 'autotrust/JEV-35B'),
            ], TemplateType.jev)
        ],
        JevModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=[],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'decision']))


class ClefModelLoader(ScoringModelLoader, Qwen3_5Loader):
    head_cls = ClefJointSchemaHead


register_model(
    ModelMeta(
        MLLMModelType.clef, [ModelGroup([
            Model('Cloudflare/clef', 'Cloudflare/clef'),
        ], TemplateType.clef)],
        ClefModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=[],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'decision']))


class OmniJevModelLoader(ScoringModelLoader, Qwen3_5Loader):
    head_cls = OmniJevHead

    @staticmethod
    def _prepare_option_tokens(model, processor, model_dir: str) -> None:
        saved_ids = getattr(model.config, 'omnijev_option_token_ids', None)
        if saved_ids is not None:
            # A full checkpoint already contains the trained embedding rows. Loading the
            # factory new_tok_emb.pt here would silently reset them after fine-tuning.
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

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        model = Qwen3_5Loader.get_model(self, model_dir, config, processor, model_kwargs)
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
        head = self.build_head(model, model_dir, config)
        head.set_marker_lengths(len(self._omnijev_open_ids), len(self._omnijev_close_ids))
        self.attach_scoring_head(model, head)
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(model, model_dir)
        return model

    def _forward_dispatch_state(self, model: PreTrainedModel, head: ScoringHead, origin_forward) -> Dict[str, Any]:
        for p in head.parameters():
            p.requires_grad_(True)
        open_ids = getattr(self, '_omnijev_open_ids', None)
        close_ids = getattr(self, '_omnijev_close_ids', None)
        tokenizer = getattr(self, '_omnijev_tokenizer', None)
        if not open_ids or not close_ids or tokenizer is None:
            raise RuntimeError('OmniJevModelLoader.attach_scoring_head needs the option tokens registered first; go '
                               'through get_model (which runs add_option_tokens), not attach_scoring_head directly.')
        return {
            'head': head,
            'origin_forward': origin_forward,
            'backbone_model': model,
            'tokenizer': tokenizer,
            'open_ids': open_ids,
            'close_ids': close_ids
        }

    @staticmethod
    @contextmanager
    def _grad_ckpt_disabled(backbone_model):
        touched = [m for m in backbone_model.modules() if getattr(m, 'gradient_checkpointing', False)]
        for m in touched:
            m.gradient_checkpointing = False
        try:
            yield
        finally:
            for m in touched:
                m.gradient_checkpointing = True

    @staticmethod
    def _omnijev_branch_forward(self, *args, head, origin_forward, backbone_model, tokenizer, open_ids, close_ids,
                                **kwargs):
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
            with OmniJevModelLoader._grad_ckpt_disabled(backbone_model):
                outs = branch_questions(
                    origin_forward,
                    penc,
                    qrows,
                    dev,
                    open_ids,
                    close_ids,
                    lm_head=lm_head,
                    prefix_pos=ppos,
                    pad_id=pad_id)
            per_question_features.extend(outs)
            q_cursor += nq

        return head.forward_features(per_question_features, meta)

    _scoring_dispatcher = staticmethod(_omnijev_branch_forward)


register_model(
    ModelMeta(
        MLLMModelType.omnijev,
        [ModelGroup([
            Model('AI-ModelScope/OmniJev', 'AI-ModelScope/OmniJev'),
        ], TemplateType.omnijev)],
        OmniJevModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=[],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'decision']))


class KevModelLoader(ScoringModelLoader, Qwen3_5Loader):

    head_cls = KevPointerHead

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        # Adapter-only footgun: a kev repo passed directly to --model has no config.json / base weights.
        if not os.path.isfile(os.path.join(model_dir, 'config.json')):
            raise ValueError(f'{model_dir!r} is an adapter-only Kev checkpoint (no config.json, no base weights). Use '
                             '--model Qwen/Qwen3.5-{0.8,4,9}B-Base --model_type kev --adapters <kev adapter dir>, and '
                             'export KEV_HEAD=<adapter dir>/head.pt (see examples/train/decision/kev.sh).')
        model = super().get_model(model_dir, config, processor, model_kwargs)
        mapping = {r'^layers\.(?=\d)': r'model.language_model.layers.'}
        mapping.update(getattr(model, '_checkpoint_conversion_mapping', None) or {})
        model._checkpoint_conversion_mapping = mapping
        if not is_hybrid(model):
            raise ValueError('Kev requires the hybrid (gated-deltanet linear-attention) Qwen3.5 backbone '
                             '(config.text_config.layer_types); point --model at a Qwen3.5-*-Base '
                             'checkpoint.')
        return model

    def _forward_dispatch_state(self, model: PreTrainedModel, head: ScoringHead, origin_forward) -> Dict[str, Any]:
        return {'head': head, 'origin_forward': origin_forward, 'backbone_model': model}

    @staticmethod
    def _kev_forward(self, *args, head: ScoringHead, origin_forward, backbone_model, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError('Decision forward requires decision_meta from KevTemplate._encode '
                             '(kinds / n_options / decide_idx / opt_idx); got none.')
        kwargs.pop('labels', None)
        kwargs['return_dict'] = True
        if kev_branch_enabled():
            tokenizer = getattr(backbone_model, 'processor', None)
            tokenizer = getattr(tokenizer, 'tokenizer', tokenizer)
            pad_id = tokenizer.pad_token_id if tokenizer is not None and tokenizer.pad_token_id is not None else 0
            out = kev_forward_branch(origin_forward, head, backbone_model, kwargs, meta, pad_id=pad_id)
            if out is not None:
                return out
        kwargs['output_hidden_states'] = True
        output = origin_forward(*args, **kwargs)
        hidden_states = output.hidden_states[-1]
        return head(hidden_states, None, meta)

    _scoring_dispatcher = staticmethod(_kev_forward)


register_model(
    ModelMeta(
        MLLMModelType.kev, [
            ModelGroup([
                Model('jaredpalmer/kev-0.8b', 'jaredpalmer/kev-0.8b'),
                Model('jaredpalmer/kev-4b', 'jaredpalmer/kev-4b'),
                Model('jaredpalmer/kev-9b', 'jaredpalmer/kev-9b'),
            ], TemplateType.kev)
        ],
        KevModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=[],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['decision']))


def noncausal_full_attention_mask(padding_mask: torch.Tensor, seq_len: int, device_type: Optional[str] = None):
    """2D padding mask -> the per-layer `full_attention` mask.

    The broadcastable `[B, 1, 1, S]` view is enough on GPU, but Ascend FlashAttention only accepts
    `[B, N, Sq, Skv]` / `[B, 1, Sq, Skv]` / `[1, 1, Sq, Skv]` / `[Sq, Skv]`, so on NPU the query axis
    is materialised into `[B, 1, S, S]`.
    """
    device_type = device_type or padding_mask.device.type
    full_mask = padding_mask[:, None, None, :].bool()
    if device_type == 'npu':
        full_mask = full_mask.expand(-1, -1, seq_len, -1).contiguous()
    return full_mask


def enable_noncausal_full_attention(language_model) -> None:
    """Bidirectional full attention, causal gated-deltanet: THX-02 and H2O read their markers inside ONE
    sequence, so the full-attention layers attend over the non-padding tokens in both directions while
    the linear-attention layers stay causal. Installed as a forward pre-hook on the text model, converting
    the 2D padding mask into the per-layer-type mask mapping that Qwen3.5 accepts."""
    from transformers.masking_utils import create_recurrent_attention_mask

    def mask_inputs(module, args, kwargs):
        if any(kwargs.get(key) is not None for key in ('past_key_values', 'cache')) or kwargs.get('use_cache'):
            raise ValueError('Noncausal decision forward does not support a KV cache.')
        attention_mask = kwargs.get('attention_mask')
        attention_levels = kwargs.pop('attention_levels', None)
        if isinstance(attention_mask, dict):
            return args, kwargs
        embeddings = kwargs.get('inputs_embeds')
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs['input_ids'])
        seq_len = embeddings.shape[1]
        if attention_mask is None:
            attention_mask = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        full_mask = noncausal_full_attention_mask(attention_mask, seq_len, embeddings.device.type)
        if attention_levels is not None:
            # block attention: a token sees its own level and the levels below it
            full_mask = full_mask & (attention_levels[:, None, None, :] <= attention_levels[:, None, :, None])
        kwargs['attention_mask'] = {
            'full_attention':
            full_mask,
            'linear_attention':
            create_recurrent_attention_mask(
                config=module.config, inputs_embeds=embeddings, attention_mask=attention_mask),
        }
        return args, kwargs

    language_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)


# THX-02's original entry point (kept as an alias for external plugins).
enable_thx02_noncausal_attention = enable_noncausal_full_attention


class Thx02ModelLoader(ScoringModelLoader, Qwen3_5Loader):
    """THX-02: a Qwen3.5 hybrid backbone (vision + gated-deltanet/full attention) with noncausal full
    attention and an inline readout head. The repo's top-level `config.json` is THX-02's own
    (`model_type: thx02`) and carries the backbone configuration under `backbone_config`; the backbone
    weights (`model.safetensors`) are stored without the `model.` prefix and without an lm_head."""
    head_cls = Thx02ReadoutHead

    def get_config(self, model_dir: str) -> PretrainedConfig:
        config_file = os.path.join(model_dir, 'config.json')
        with open(config_file, 'r') as f:
            top = json.load(f)
        if top.get('model_type') != 'thx02' or 'backbone_config' not in top:
            return super().get_config(model_dir)
        from transformers import Qwen3_5Config
        return Qwen3_5Config(**top['backbone_config'])

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        processor = super().get_processor(model_dir, config)
        decision_config = load_thx02_decision_config(model_dir)
        # Preserve the effective processor settings (including an environment override)
        # in full checkpoints, which do not carry the factory decision_config.json.
        config.thx02_decision_config = decision_config
        # Answer codes (A, B, ..., one token each) and the image pixel bounds THX-02 was trained with. These
        # bounds are the model's own; `--max_pixels` still applies first (the template rescales larger images
        # before the processor), so it can lower the resolution down to 65536 px but not raise it above the bound.
        processor.thx02_codes = list(decision_config['codes'])
        max_pixels = int(decision_config.get('max_pixels') or 262144)
        processor.image_processor.size = {'shortest_edge': 65536, 'longest_edge': max_pixels}
        return processor

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        model = Qwen3_5Loader.get_model(self, model_dir, config, processor, model_kwargs)
        if self.return_dummy_model:
            return model
        enable_noncausal_full_attention(model.model.language_model)
        # The forward never applies lm_head. THX-02 ties it to embed_tokens (no extra memory, gets gradients
        # through the embeddings); should a config ever untie it, freeze the copy so full fine-tuning under DDP
        # does not see a parameter without gradients.
        lm_head, embeddings = model.get_output_embeddings(), model.get_input_embeddings()
        if lm_head is not None and lm_head.weight.data_ptr() != embeddings.weight.data_ptr():
            lm_head.weight.requires_grad_(False)
        head = self.build_head(model, model_dir, config)
        self.attach_scoring_head(model, head)
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(model, model_dir)
        return model

    def _forward_dispatch_state(self, model: PreTrainedModel, head: ScoringHead, origin_forward) -> Dict[str, Any]:
        # _thx02_forward calls the backbone (self.model) directly; origin_forward is not needed.
        return {'head': head}

    @staticmethod
    def _thx02_forward(self, *args, head: ScoringHead, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError('THX-02 forward requires decision_meta from Thx02Template._encode.')
        for key in ('labels', 'logits_to_keep', 'output_hidden_states', 'return_dict', 'text_position_ids'):
            kwargs.pop(key, None)
        kwargs['use_cache'] = False
        # The readout reads the normalized last hidden state at each marker; the base model's lm_head is
        # never applied (THX-02 ships none), so call the Qwen3.5 backbone directly.
        output = self.model(*args, **kwargs)
        return head(output.last_hidden_state, None, meta)

    _scoring_dispatcher = staticmethod(_thx02_forward)


register_model(
    ModelMeta(
        MLLMModelType.thx02, [ModelGroup([
            Model('HAL-X/THX-02', 'HAL-X-AI/THX-02'),
        ], TemplateType.thx02)],
        Thx02ModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=['THXDecisionModel'],
        requires=['transformers>=5.13.0', 'qwen_vl_utils>=0.0.14'],
        tags=['vision', 'decision']))


def _register_thx03_autoconfig() -> Optional[type]:
    """Teach `AutoConfig` the `thx03` model_type. The release nests the Qwen3.5 settings under `backbone_config`;
    checkpoints saved by swift are flat, and the thx03 library reads both."""
    try:
        from transformers import Qwen3_5Config
    except ImportError:
        return None
    from transformers import AutoConfig

    class Thx03Config(Qwen3_5Config):
        model_type = 'thx03'

        def __init__(self, backbone_config=None, **kwargs):
            backbone = {k: v for k, v in (backbone_config or {}).items() if k not in ('architectures', 'model_type')}
            # Not loaded, so a saved config must not announce them. `max_length` is a generation parameter to
            # transformers, which refuses to save it in a model config.
            for key in ('engram', 'box_head', 'heads', 'max_length'):
                kwargs.pop(key, None)
            super().__init__(**{**backbone, **kwargs})

    AutoConfig.register('thx03', Thx03Config, exist_ok=True)
    return Thx03Config


_THX03_CONFIG_CLS = _register_thx03_autoconfig()


class Thx03ModelLoader(Thx02ModelLoader):
    """THX-03: a Qwen3.5 hybrid backbone with block attention and a mixer head, both in `model.safetensors`
    (`backbone.*` / `head.*`). The Engram table, the box head, Proof and value search are not loaded."""
    head_cls = Thx03MixerHead
    # transformers applies the mapping in reverse when it saves, so checkpoints keep the released names
    key_mapping = {r'^backbone\.': 'model.', r'^head\.': 'scoring_head.'}
    ignored_keys = [r'^scoring_head\.', r'^grounding\.', r'\.layers\.\d+\.memory\.']

    def get_config(self, model_dir: str) -> PretrainedConfig:
        if self.attn_impl not in (None, 'sdpa'):
            raise ValueError(f'THX-03 block attention requires attn_impl=sdpa, got {self.attn_impl!r}.')
        self.attn_impl = 'sdpa'
        self.auto_config_cls = _THX03_CONFIG_CLS  # the thx03 library registers its own class for the same model_type
        config = ModelLoader.get_config(self, model_dir)
        expected = {'model_type': 'thx03', 'attention_mask': 'bbox_blocks', 'execution': 'shared_state'}
        found = {key: getattr(config, key, None) for key in expected}
        if found != expected or config.decision_head.get('head_type') != 'mixer':
            raise ValueError(f'{model_dir!r} is not a THX-03 checkpoint with a mixer head: expected {expected}, '
                             f'got {found}.')
        return config

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        processor = Qwen3_5Loader.get_processor(self, model_dir, config)
        # The pixel bounds THX-03 was trained with; `--max_pixels` can lower the resolution, not raise it.
        processor.image_processor.size = dict(config.media['images_kwargs']['size'])
        return processor

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        with self._ignore_unexpected_keys():
            model = super().get_model(model_dir, config, processor, {**model_kwargs, 'key_mapping': self.key_mapping})
        # Only for loading: otherwise an export would copy the skipped base weights over.
        model._keys_to_ignore_on_load_unexpected -= set(self.ignored_keys)
        model.register_load_state_dict_pre_hook(self._rename_released_keys)
        return model

    @classmethod
    @contextmanager
    def _ignore_unexpected_keys(cls):
        from transformers import Qwen3_5ForConditionalGeneration as model_cls
        original = model_cls._keys_to_ignore_on_load_unexpected
        model_cls._keys_to_ignore_on_load_unexpected = [*original, *cls.ignored_keys]
        try:
            yield
        finally:
            model_cls._keys_to_ignore_on_load_unexpected = original

    @classmethod
    def _rename_released_keys(cls, module, state_dict, prefix, *args) -> None:
        """`Trainer` resumes a full checkpoint with a plain `load_state_dict`, which skips `key_mapping`."""
        for key in list(state_dict):
            for pattern, target in cls.key_mapping.items():
                renamed = re.sub(pattern, target, key)
                if renamed != key:
                    state_dict[renamed] = state_dict.pop(key)

    @staticmethod
    def _thx03_forward(self, *args, head: ScoringHead, **kwargs):
        meta = kwargs.get('decision_meta')
        if meta is None:
            raise ValueError('THX-03 forward requires decision_meta from Thx03Template._encode.')
        inputs = kwargs.get('input_ids')
        if inputs is None:
            inputs = kwargs['inputs_embeds']
        # Levels of the segments (state, glue, questions, glue, readouts): the state sees only itself, the
        # questions see everything. Padding gets the top level, so no row of the mask is empty.
        levels = torch.full(inputs.shape[:2], 2, device=inputs.device)
        for row, lengths in zip(levels, meta['segment_lens']):
            values = torch.tensor([0, 1, 2, 1, 2],
                                  device=inputs.device).repeat_interleave(torch.tensor(lengths, device=inputs.device))
            start = len(row) - len(values) if meta.get('left_padding', False) else 0
            row[start:start + len(values)] = values
        return Thx02ModelLoader._thx02_forward(self, *args, head=head, attention_levels=levels, **kwargs)

    _scoring_dispatcher = staticmethod(_thx03_forward)


register_model(
    ModelMeta(
        MLLMModelType.thx03, [ModelGroup([
            Model('HAL-X/THX-03-Lite', 'HAL-X-AI/THX-03-Lite'),
        ], TemplateType.thx03)],
        Thx03ModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=['THXDecisionModel'],
        requires=['transformers>=5.13.0', 'qwen_vl_utils>=0.0.14'],
        tags=['vision', 'decision']))


def _require_h2o_two_way_support() -> None:
    """Two-way needs Qwen3.5's per-layer mask mapping, added in transformers 5.13.0."""
    try:
        from transformers.masking_utils import create_recurrent_attention_mask  # noqa: F401
    except ImportError as exc:
        import transformers
        raise RuntimeError(f'H2O runs bidirectional full attention by default (serve_config.json two_way.default), '
                           f'which requires transformers>=5.13.0; installed {transformers.__version__}. '
                           'transformers<5.13 has no create_recurrent_attention_mask and its Qwen3.5 forward does not '
                           'accept the {full_attention, linear_attention} mask mapping. Upgrade transformers or set '
                           'H2O_TWO_WAY=0 to run the one-way path.') from exc


class H2OModelLoader(Thx02ModelLoader):
    """H2O-4B: Qwen3.5 hybrid backbone + a FIXED 255-row readout loaded from `label_rows.safetensors`.

    One question per sequence, read at the final prompt token (`Answer:` prefill). The released weights
    already contain H2O's LoRA, so the checkpoint is loaded as a plain model (never via `--adapters`).

    Attention mode follows `serve_config.json` (`two_way.default = bidirectional`) and can be overridden
    with `H2O_TWO_WAY=1/0`; the per-kind temperatures are read from the matching calibration block.
    """
    head_cls = H2OReadoutHead

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        # Skip Thx02ModelLoader.get_processor: H2O ships serve_config.json, not decision_config.json.
        processor = Qwen3_5Loader.get_processor(self, model_dir, config)
        processor.h2o_labels = load_h2o_labels(model_dir)
        return processor

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        model = Qwen3_5Loader.get_model(self, model_dir, config, processor, model_kwargs)
        if self.return_dummy_model:
            # Template._get_model() rebuilds a meta-device stand-in inside DataLoader workers just to read
            # `get_rope_index`; patching attention hooks or freezing weights on it is meaningless.
            return model
        if resolve_h2o_two_way(model_dir):
            _require_h2o_two_way_support()
            language_model = getattr(model.model, 'language_model', None) or model.model
            enable_noncausal_full_attention(language_model)
        # The decision forward never applies lm_head. H2O ties lm_head to embed_tokens, so freezing an
        # untied copy avoids a no-gradient parameter under DDP; LoRA does not touch either.
        lm_head, embeddings = model.get_output_embeddings(), model.get_input_embeddings()
        if lm_head is not None and embeddings is not None and lm_head.weight.data_ptr() != embeddings.weight.data_ptr():
            lm_head.weight.requires_grad_(False)
        head = self.build_head(model, model_dir, config)
        self.attach_scoring_head(model, head)
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(model, model_dir)
        return model

    def _forward_dispatch_state(self, model: PreTrainedModel, head: ScoringHead, origin_forward) -> Dict[str, Any]:
        # _h2o_forward calls the backbone (self.model) directly; origin_forward is not needed.
        return {'head': head}

    @staticmethod
    def _h2o_forward(self, *args, head: ScoringHead, **kwargs):
        meta = kwargs.pop('decision_meta', None)
        if meta is None:
            raise ValueError('H2O forward requires decision_meta from H2OTemplate._encode.')
        for key in ('labels', 'logits_to_keep', 'output_hidden_states', 'return_dict', 'text_position_ids'):
            kwargs.pop(key, None)
        kwargs['use_cache'] = False
        output = self.model(*args, **kwargs)
        return head(output.last_hidden_state, None, meta)

    _scoring_dispatcher = staticmethod(_h2o_forward)


register_model(
    ModelMeta(
        MLLMModelType.h2o, [ModelGroup([Model('h2oai/h2o-lightning-4b', 'h2oai/h2o-lightning-4b')], TemplateType.h2o)],
        H2OModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=[],
        requires=['transformers>=5.13.0', 'qwen_vl_utils>=0.0.14'],
        tags=['vision', 'decision']))

# The release records 5.17.0, but training also works on the user's 5.13.1 environment.
D3_TRANSFORMERS_REQUIREMENT = 'transformers>=5.13.1'


class D3ModelLoader(ScoringModelLoader):
    head_cls = D3ReadoutHead

    def get_config(self, model_dir):
        from transformers.utils.versions import require_version
        require_version(D3_TRANSFORMERS_REQUIREMENT)
        from transformers import Qwen3_5Config
        if self.model_info.task_type != 'decision':
            raise ValueError('D3 requires task_type=decision.')
        if self.attn_impl not in (None, 'sdpa'):
            raise ValueError('D3 currently requires attn_impl=sdpa.')
        if self.model_info.quant_method:
            raise ValueError('D3 quantization is not supported.')
        if self.new_special_tokens or self.init_strategy is not None or self.rope_scaling:
            raise ValueError('D3 does not support changing release tokens, weights or RoPE configuration.')
        self.attn_impl = 'sdpa'
        self.auto_config_cls = Qwen3_5Config
        config = super().get_config(model_dir)
        if getattr(config, 'quantization_config', None):
            raise ValueError('D3 quantized backbones are not supported.')
        saved_meta = D3ReadoutHead._read_saved_meta(model_dir)
        self._d3_shapes = None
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

    def get_processor(self, model_dir, config):
        from transformers import AutoTokenizer
        self.auto_tokenizer_cls = AutoTokenizer
        tokenizer = super().get_processor(model_dir, config)
        tokenizer.padding_side = 'left'
        if os.path.isfile(os.path.join(model_dir, 'decision_config.json')):
            tokenizer.d3_config = load_d3_config(model_dir, tokenizer)
        else:
            saved_meta = D3ReadoutHead._read_saved_meta(model_dir)
            if saved_meta is None:
                raise FileNotFoundError(f'D3 decision metadata not found under {model_dir!r}.')
            tokenizer.d3_config = saved_meta['decision_config']
        return tokenizer

    def get_model(self, model_dir, config, processor, model_kwargs):
        from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5PreTrainedModel
        self.auto_model_cls = Qwen3_5ForConditionalGeneration
        keep = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, model_kwargs)
        with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5PreTrainedModel, keep):
            model = ModelLoader.get_model(self, model_dir, config, processor, model_kwargs)
        if self.return_dummy_model:
            return model
        expected = {name: list(tensor.shape) for name, tensor in model.model.state_dict().items()}
        if self._d3_shapes is not None and self._d3_shapes != expected:
            missing = sorted(set(expected) - set(self._d3_shapes))
            extra = sorted(set(self._d3_shapes) - set(expected))
            wrong = [
                name for name in expected.keys() & self._d3_shapes.keys() if expected[name] != self._d3_shapes[name]
            ]
            raise ValueError(f'D3 native backbone tensors differ: missing={missing}, extra={extra}, shape={wrong}.')
        enable_noncausal_full_attention(model.model.language_model)
        return self._attach_head(model, model_dir, config)

    @staticmethod
    def _d3_forward(self, *args, head, origin_forward, **kwargs):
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
        # The release counts left padding in positions; the shared training collator does not.
        inputs = kwargs.get('input_ids')
        if inputs is None:
            inputs = kwargs['inputs_embeds']
        batch, width = inputs.shape[:2]
        kwargs['position_ids'] = torch.arange(width, device=inputs.device).expand(batch, -1)
        output = self.model.language_model(**kwargs, use_cache=False, return_dict=True)
        return head(output.last_hidden_state, None, meta)

    _scoring_dispatcher = staticmethod(_d3_forward)


register_model(
    ModelMeta(
        MLLMModelType.d3,
        [ModelGroup([Model(ms_model_id='vllm-sr/d3-flash', hf_model_id='vllm-sr/d3-flash')], TemplateType.d3)],
        D3ModelLoader,
        model_arch=ModelArch.qwen3_5,
        task_type='decision',
        architectures=[],
        requires=[D3_TRANSFORMERS_REQUIREMENT],
        tags=['decision']))


class StartLuxModelLoader(ScoringModelLoader, Qwen3_5Loader):

    head_cls = StartLuxLetterHead

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        self._startlux_tokenizer = self._get_tokenizer(processor)
        return super().get_model(model_dir, config, processor, model_kwargs)

    def build_head(self, model: PreTrainedModel, model_dir: str, config: PretrainedConfig) -> ScoringHead:
        return self.head_cls.from_pretrained(
            model_dir, model=model, config=config, tokenizer=getattr(self, '_startlux_tokenizer', None))


register_model(
    ModelMeta(
        MLLMModelType.startlux, [
            ModelGroup([
                Model('StartLuxAI/StartLux-Decision-v1.1-4B-AutoThink',
                      'startlux-models/StartLux-Decision-v1.1-4B-AutoThink'),
                Model('StartLuxAI/StartLux-Decision-v1.1-9B-AutoThink',
                      'startlux-models/StartLux-Decision-v1.1-9B-AutoThink'),
                Model('StartLuxAI/StartLux-Decision-v1.1-27B-AutoThink',
                      'startlux-models/StartLux-Decision-v1.1-27B-AutoThink'),
            ], TemplateType.startlux)
        ],
        StartLuxModelLoader,
        model_arch=ModelArch.qwen2_vl,
        task_type='decision',
        architectures=[],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'decision']))


class GenericDecisionLoader(ScoringModelLoader):
    head_cls = JevVerbalizerHead

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        model = ModelLoader.get_model(self, model_dir, config, processor, model_kwargs)
        tokenizer = self._get_tokenizer(processor)
        head = self.head_cls.from_tokenizer(tokenizer, config=config)
        self.attach_scoring_head(model, head)
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(model, model_dir)
        return model


register_model(
    ModelMeta(
        LLMModelType.generic_decision, [],
        GenericDecisionLoader,
        template=TemplateType.generic_decision,
        task_type='decision',
        architectures=[],
        tags=['decision']))


class LayaModelLoader(ScoringModelLoader):

    head_cls = LayaHead

    @staticmethod
    def _resolve_checkpoint(model_dir: str) -> str:
        candidates = [
            os.environ.get('LAYA_CHECKPOINT'), model_dir,
            os.path.join(model_dir, 'typed-decisions'),
            os.path.join(model_dir, 'multilingual')
        ]
        for cand in candidates:
            if cand and (os.path.isfile(os.path.join(cand, 'model.safetensors'))
                         or os.path.isfile(os.path.join(cand, 'model.safetensors.index.json'))):
                return cand
        # Processor-only loads (load_model=False) may see a config/tokenizer-only snapshot with no
        # weights downloaded yet; the encoder config still identifies the checkpoint layout.
        # Weight-backed candidates above keep priority, so get_model behaviour is unchanged.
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

    def get_config(self, model_dir: str) -> PretrainedConfig:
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
        config = AutoConfig.from_pretrained(config_dir, trust_remote_code=self.default_trust_remote_code)
        # Same as ModernBertLoader: disable the ModernBERT reference compile path.
        config.reference_compile = False
        return config

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        from transformers import AutoTokenizer
        ckpt = self._resolve_checkpoint(model_dir)
        tok_dir = os.path.join(ckpt, 'tokenizer')
        if not os.path.isfile(os.path.join(tok_dir, 'tokenizer_config.json')):
            tok_dir = ckpt
        return AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=self.default_trust_remote_code)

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

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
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
            enc_sd = {k: v for k, v in weights.items() if not k.startswith('scoring_head.')}
            head_sd = {k[len('scoring_head.'):]: v for k, v in weights.items() if k.startswith('scoring_head.')}
        if not enc_sd:
            raise ValueError(f'Laya checkpoint {ckpt!r} carries no backbone weights.')

        model = AutoModel.from_config(config)
        missing, unexpected = model.load_state_dict(enc_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'Laya encoder strict load failed: missing={missing}, unexpected={unexpected}')
        if self.torch_dtype is not None:
            model = model.to(self.torch_dtype)

        head = self.build_head(model, ckpt, config)
        if head_sd:
            missing_h, unexpected_h = head.load_state_dict(head_sd, strict=False)
            if unexpected_h or missing_h:
                raise RuntimeError(f'Laya head strict load failed: missing={missing_h}, unexpected={unexpected_h}')
        self.attach_scoring_head(model, head)
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(model, model_dir)
        return model


register_model(
    ModelMeta(
        LLMModelType.laya,
        [ModelGroup([
            Model('convaiinnovations/laya', 'convaiinnovations/laya'),
        ], TemplateType.laya)],
        LayaModelLoader,
        template=TemplateType.laya,
        task_type='decision',
        architectures=[],
        requires=['transformers>=4.48'],
        tags=['decision', 'bert']))
