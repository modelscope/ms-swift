# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import ModelArch, ModelLoader, register_model


@register_model
class HY4FlashLoader(ModelLoader):
    model_type = 'hy_v4_flash'
    model_cls = 'transformers.models.hy_v4_flash.modeling_hy_v4_flash:HYV4FlashForCausalLM'
    architectures = ['HYV4FlashForCausalLM']
    template = 'hy_v4_flash'
    is_moe = True
    models = ['Tencent-Hunyuan/Hy4-Flash']

    def process_config(self, config):
        # Match the vendor training path: its checkpoint lookup-table vocabulary differs from the config.
        text_config = getattr(config, 'text_config', config)
        text_config.engram_layer_ids = None
        config.output_router_logits = False
        return config

    def process_model(self, model):
        model = super().process_model(model)
        # Disabled engram layers must not remain in PEFT's FSDP wrapping candidates.
        names = {type(module).__name__ for module in model.modules()}
        for module in model.modules():
            no_split = getattr(module, '_no_split_modules', None)
            if no_split:
                module._no_split_modules = [name for name in no_split if name in names]
        return model


@register_model
class HY4FlashVLLoader(HY4FlashLoader):
    model_type = 'hy_v4_flash_vl'
    model_cls = 'transformers.models.hy_v4_flash.modeling_hy_v4_flash:HYV4FlashForConditionalGeneration'
    architectures = ['HYV4FlashForConditionalGeneration']
    template = 'hy_v4_flash_vl'
    is_multimodal = True
    tags = ['vision', 'video']
    models = ['Tencent-Hunyuan/Hy4-Flash-VL']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model=['model.language_model', 'lm_head'], vision_tower='model.vision_tower')

    def prepare_model_for_training(self, model, strategy) -> None:
        import torch
        from transformers.utils import is_torch_npu_available
        from twinkle.model.transformers.strategy import NativeFSDPStrategy

        from swift.dev.utils import get_env_args

        if is_torch_npu_available() and torch.npu.get_device_name().startswith('Ascend910_93'):
            self._patch_fp8_round_trip()

        if isinstance(strategy, NativeFSDPStrategy) and get_env_args('NGRAM_EMBEDDING_CPU_OFFLOAD', bool, False):
            self._offload_engram_embedding(model)

    @staticmethod
    def _patch_fp8_round_trip() -> None:
        import torch
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hy4

        if getattr(hy4._fp8_round_trip, '_swift_npu', False):
            return
        original = hy4._fp8_round_trip

        def fp8_round_trip(x):
            if x.device.type != 'npu':
                return original(x)
            scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448
            values = (x.detach() / scale).clamp(-448, 448).float()
            # E4M3FN has three fraction bits and a fixed step below the smallest normal.
            exponent = values.abs().clamp_min(2**-6).view(torch.int32) & 0x7f800000
            step = exponent.view(torch.float32) / 8
            rounded = (torch.round(values / step) * step).to(x.dtype) * scale
            return x + (rounded - x).detach()

        fp8_round_trip._swift_npu = True
        hy4._fp8_round_trip = fp8_round_trip

    def _offload_engram_embedding(self, model) -> None:
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hy4
        from twinkle.model.host_embedding import HostEmbedding
        from twinkle.utils.safetensors import SafetensorLazyLoader

        with SafetensorLazyLoader(self.model_info.model_dir) as loader:
            state = loader.get_state_dict()
            for layer in model.modules():
                if not isinstance(layer, hy4.HYV4FlashEngramLayer):
                    continue
                group = layer.multi_head_embedding
                table = group.embedding
                if isinstance(table, HostEmbedding):
                    continue
                # Non-source ranks still have meta weights before FSDP captures the model state.
                if table.weight.is_meta:
                    key = f'model.layers.{layer.layer_id - 1}.engram_layer.multi_head_embedding.embedding.weight'
                    table.load_state_dict({'weight': state[key].load().to(table.weight.dtype)}, assign=True)
                group.embedding = HostEmbedding(table)
