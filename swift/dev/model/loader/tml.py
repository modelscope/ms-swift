# Copyright (c) ModelScope Contributors. All rights reserved.
from functools import partial

from .base import ModelArch, ModelLoader, register_model


def _mark_fp32_modules(model, dequantize_release):
    # transformers keeps the router gate, short convs and input/gate projections in fp32
    # (_keep_in_fp32_modules_strict) inside otherwise-bf16 decoder layers; FSDP parameter groups require
    # a uniform storage dtype. Downcast dequantized release experts to the compute dtype, then mark the
    # topmost uniform-fp32 subtrees keep_fp32 so twinkle's _shard_fp32_modules shards them in their own
    # fp32 group (mp_policy='no') instead of failing the bf16 layer group (M61).
    import torch

    compute_dtype = model.dtype
    if compute_dtype == torch.float32:
        return
    if dequantize_release:
        for name, param in model.named_parameters():
            if '.mlp.experts.' in name and param.dtype == torch.float32:
                param.data = param.data.to(compute_dtype)

    parent = {}
    for module in model.modules():
        for child in module.children():
            parent[child] = module

    def uniform_fp32(m):
        params = list(m.parameters())
        return bool(params) and all(p.dtype == torch.float32 for p in params)

    for module in model.modules():
        if not uniform_fp32(module):
            continue
        ancestor = parent.get(module)
        if ancestor is not None and uniform_fp32(ancestor):
            continue  # a topmost fp32 ancestor already covers this subtree
        module.keep_fp32 = True


def _align_adapter_dtypes(model):
    """Cast adapter inputs to the adapter dtype: the router emits FP32 activations by design."""
    import torch

    armed = {'done': False}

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
            ModelLoader.compat_cast_module_inputs(
                [target for target in (sub, getattr(sub, 'base_layer', None)) if target is not None], weight.dtype)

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
    """`_no_split_modules` must name the decoder classes the model instantiates."""
    base = getattr(model, 'model', model)
    language_model = getattr(base, 'language_model', base)
    layers = getattr(language_model, 'layers', None)
    if layers is None:
        return
    names = sorted({type(layer).__name__ for layer in layers})
    if names:
        model._no_split_modules = names


@register_model
class Inkling2LoopLoader(ModelLoader):
    model_type = 'inkling2_loop'
    model_cls = 'transformers:Inkling2LoopForConditionalGeneration'
    architectures = ['Inkling2LoopForConditionalGeneration']
    template = 'inkling2_loop'
    requires = ['transformers>=5.24.0']
    tags = ['vision']
    is_multimodal = True
    is_moe = True
    # No bridge conversion exists yet (main declares the key without an implementation).
    mcore_model_type = None
    additional_saved_files = ['generation_config.json']
    models = ['thinkingmachines/Inkling-2-Mini']

    _dequantize_release = False

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            vision_tower='model.vision_tower',
            aligner='model.vision_tower.merger',
            lm_head='lm_head',
            moe_block='Inkling2LoopExperts',
        )

    def build_config(self, model_dir, **kwargs):
        config = super().build_config(model_dir, **kwargs)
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

    def build_model(self, model_dir, config, processor, **kwargs):
        import torch

        model_cls = self._resolve_load_model_cls()
        original = model_cls._get_dtype_plan

        def dtype_plan(model, dtype):
            plan = original(model, dtype)
            if self._dequantize_release:
                # Preserve FP32 amax/denominator until expert dequantization is complete.
                plan['model.language_model.layers.*.mlp.experts.*'] = torch.float32
            return plan

        model_cls._get_dtype_plan = dtype_plan
        try:
            return super().build_model(model_dir, config, processor, **kwargs)
        finally:
            model_cls._get_dtype_plan = original

    def build_model_from_config(self, config, processor, **kwargs):
        # The dtype-plan patch only steers weight loading; meta construction needs none of it.
        return super().build_model_from_config(config, processor, **kwargs)

    def process_model(self, model):
        # Trainer resume reads native state_dict keys, not the release aliases.
        model = super().process_model(model)
        model.save_pretrained = partial(model.save_pretrained, save_original_format=False)
        _set_wrap_classes(model)
        _align_adapter_dtypes(model)
        _autocast_forward(model)
        _mark_fp32_modules(model, getattr(self, '_dequantize_release', False))
        return model
