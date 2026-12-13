# Copyright (c) ModelScope Contributors. All rights reserved.
from functools import partial

from swift.template import TemplateType
from ..constant import MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model


def _align_adapter_dtypes(model):
    """Cast adapter inputs to the adapter dtype: the router emits FP32 activations by design."""
    import torch

    armed = {'done': False}

    def cast(dtype):

        def pre_hook(module, args, kwargs=None):
            new_args = tuple(
                arg.to(dtype) if torch.is_tensor(arg) and arg.is_floating_point() and arg.dtype != dtype else arg
                for arg in args)
            return new_args, kwargs or {}

        return pre_hook

    def install(module, args):
        if armed['done']:
            return
        armed['done'] = True
        for sub in module.modules():
            adapters = getattr(sub, 'lora_A', None)
            if not isinstance(adapters, torch.nn.ModuleDict) or not len(adapters):
                continue
            weight = getattr(next(iter(adapters.values())), 'weight', None)
            if weight is None:
                continue
            for target in (sub, getattr(sub, 'base_layer', None)):
                if target is not None:
                    target.register_forward_pre_hook(cast(weight.dtype), with_kwargs=True)

    model.register_forward_pre_hook(install)


def _autocast_forward(model):
    """Run the forward under bf16 autocast: the FP32 router feeds bf16 adapter projections."""
    import torch
    from functools import wraps

    original = model.forward

    @wraps(original)
    def forward(*args, **kwargs):
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            return original(*args, **kwargs)

    model.forward = forward


def _set_wrap_classes(model):
    """`_no_split_modules` must name the four decoder classes the model instantiates."""
    base = getattr(model, 'model', model)
    language_model = getattr(base, 'language_model', base)
    layers = getattr(language_model, 'layers', None)
    if layers is None:
        return
    names = sorted({type(layer).__name__ for layer in layers})
    if names:
        model._no_split_modules = names


class Inkling2LoopLoader(ModelLoader):
    default_trust_remote_code = False

    @staticmethod
    def _require_native_model():
        try:
            from transformers import Inkling2LoopForConditionalGeneration
        except ImportError as error:
            raise ImportError(
                'Install transformers>=5.24.0 for native Inkling2LoopForConditionalGeneration support.') from error
        return Inkling2LoopForConditionalGeneration

    def get_config(self, model_dir):
        self._require_native_model()
        config = super().get_config(model_dir)
        quantization = getattr(config, 'quantization_config', None)
        self._dequantize_release = (
            isinstance(quantization, dict) and quantization.get('quant_method') == 'modelopt'
            and quantization.get('quant_algo') == 'NVFP4')
        if self._dequantize_release:
            # Native conversion ops decode the release experts without a ModelOpt quantizer.
            del config.quantization_config
            self.model_info.quant_method = None
            self.model_info.quant_bits = None
        return config

    def get_model(self, model_dir, config, processor, model_kwargs):
        model_cls = self._require_native_model()
        self.auto_model_cls = model_cls
        self.leaf_modules = ['Inkling2LoopExperts']
        original = model_cls._get_dtype_plan

        def dtype_plan(model, dtype):
            import torch

            plan = original(model, dtype)
            if self._dequantize_release:
                # Preserve FP32 amax/denominator until expert dequantization is complete.
                plan['model.language_model.layers.*.mlp.experts.*'] = torch.float32
            return plan

        model_cls._get_dtype_plan = dtype_plan
        try:
            model = super().get_model(model_dir, config, processor, model_kwargs)
        finally:
            model_cls._get_dtype_plan = original
        # Trainer resume reads native state_dict keys, not the release aliases.
        model.save_pretrained = partial(model.save_pretrained, save_original_format=False)
        _set_wrap_classes(model)
        _align_adapter_dtypes(model)
        _autocast_forward(model)
        return model


register_model(
    ModelMeta(
        MLLMModelType.inkling2_loop,
        [ModelGroup([Model('thinkingmachines/Inkling-2-Mini', 'thinkingmachines/Inkling-2-Mini')])],
        Inkling2LoopLoader,
        template=TemplateType.inkling2_loop,
        architectures=['Inkling2LoopForConditionalGeneration'],
        model_arch=ModelArch.inkling2_loop,
        mcore_model_type='inkling2_loop',
        additional_saved_files=['generation_config.json'],
        lora_exclude_modules=('sink_proj', 'sconv', 'message_gate', '.mlp.gate'),
        tags=['vision', 'moe'],
    ))
