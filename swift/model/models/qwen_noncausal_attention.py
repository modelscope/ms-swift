# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from typing import Optional


def noncausal_full_attention_mask(padding_mask: torch.Tensor, seq_len: int, device_type: Optional[str] = None):
    device_type = device_type or padding_mask.device.type
    full_mask = padding_mask[:, None, None, :].bool()
    if device_type == 'npu':
        # Ascend FlashAttention requires the query axis to be materialised.
        full_mask = full_mask.expand(-1, -1, seq_len, -1).contiguous()
    return full_mask


def enable_noncausal_full_attention(language_model) -> None:
    """Make Qwen3.5 full-attention layers bidirectional and keep gated-deltanet causal."""
    from transformers.masking_utils import create_recurrent_attention_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    attn_impl = language_model.config._attn_implementation or 'eager'
    flash = attn_impl.startswith('flash_attention_')
    if flash:
        for layer in language_model.modules():
            if isinstance(layer, Qwen3_5Attention):
                layer.is_causal = False

    def mask_inputs(module, args, kwargs):
        if any(kwargs.get(key) is not None for key in ('past_key_values', 'cache')) or kwargs.get('use_cache'):
            raise ValueError('Noncausal decision forward does not support a KV cache.')
        attention_mask = kwargs.get('attention_mask')
        if isinstance(attention_mask, dict):
            return args, kwargs
        if kwargs.get('cu_seq_lens_q') is not None and attention_mask is None and not flash:
            raise ValueError('Padding-free bidirectional Qwen3.5 requires FlashAttention.')
        if flash and attention_mask is None:
            # FlashAttention and the gated-delta kernels take their packed boundaries from cu_seq_lens_q.
            kwargs['attention_mask'] = {'full_attention': None, 'linear_attention': None}
            return args, kwargs
        embeddings = kwargs.get('inputs_embeds')
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs['input_ids'])
        if attention_mask is None:
            attention_mask = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        full_mask = attention_mask if flash else noncausal_full_attention_mask(attention_mask, embeddings.shape[1])
        if attn_impl == 'eager':
            full_mask = torch.zeros_like(full_mask, dtype=embeddings.dtype).masked_fill(~full_mask, float('-inf'))
        kwargs['attention_mask'] = {
            'full_attention':
            full_mask,
            'linear_attention':
            create_recurrent_attention_mask(
                config=module.config, inputs_embeds=embeddings, attention_mask=attention_mask),
        }
        return args, kwargs

    language_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)
