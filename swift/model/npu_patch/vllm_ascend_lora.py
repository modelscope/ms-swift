# Copyright (c) ModelScope Contributors. All rights reserved.
"""vLLM-Ascend LoRA compatibility patches for the native expert runtime."""
from __future__ import annotations


def _supports_vllm_ascend_fused_moe_lora() -> bool:
    """Return whether the installed plugin provides an Ascend MoE LoRA wrapper."""
    try:
        # Import ops first: its MoE implementation imports sync_lora_context,
        # whereas importing the LoRA module first re-enters that unfinished module.
        import vllm_ascend.ops  # noqa: F401
        from vllm_ascend.lora.fused_moe import AscendFusedMoEWithLoRA
    except (ImportError, AttributeError):
        return False
    return AscendFusedMoEWithLoRA is not None


def _patch_vllm_ascend_moe_lora_reload(wrapper_cls=None) -> None:
    """Let AutoWeightsLoader pass checkpoint expert names through the LoRA wrapper."""
    if wrapper_cls is None:
        if not _supports_vllm_ascend_fused_moe_lora():
            return
        from vllm_ascend.lora.fused_moe import AscendFusedMoEWithLoRA
        wrapper_cls = AscendFusedMoEWithLoRA
    # Keep native implementations, including fixes backported by the plugin.
    if callable(getattr(wrapper_cls, 'load_weights', None)):
        return

    def load_weights(self, weights):
        # Older FusedMoE owns parameters directly; newer MoERunner delegates
        # to routed_experts. Return names that exist on this wrapper.
        routed_experts = hasattr(self.base_layer, 'routed_experts')
        prefix = 'base_layer.routed_experts.' if routed_experts else 'base_layer.'

        def checkpoint_weights():
            for name, weight in weights:
                # PEFT target_parameters can nest ParamWrappers. The native
                # RoutedExperts loader matches checkpoint names relative to
                # experts, without those training-only wrapper prefixes.
                if routed_experts:
                    while name.startswith('base_layer.'):
                        name = name.removeprefix('base_layer.')
                yield name, weight

        for name in self.base_layer.load_weights(checkpoint_weights()):
            yield f'{prefix}{name}'

    wrapper_cls.load_weights = load_weights


def patch_vllm_ascend_lora_runtime() -> None:
    """Patch checkpoint reload for native vLLM-Ascend MoE LoRA wrappers."""
    _patch_vllm_ascend_moe_lora_reload()


__all__ = ['patch_vllm_ascend_lora_runtime']
