# Copyright (c) ModelScope Contributors. All rights reserved.
"""The post-build fixes Unlimited-OCR's remote code needs.

* ``embed_tokens`` clones its output: the tower writes into the embedding output in place, which
  breaks autograd.
* The SAM tower, the vision tower, the projector and the decoder move their output onto the input's
  device: under a multi-GPU load their outputs land on different devices.
* The R-SWA ring window: transformers rewrites a 4D 0/-inf mask into a 0/1 binary one, so the
  decoder's ``_prepare_4d_causal_attention_mask`` passes 4D masks through untouched.
* ``image_newline`` / ``view_seperator`` are bare parameters concatenated inside forward; they must
  sit on the vision tower's device.
* A multi-GPU forward aligns tensors before ``torch.cat`` / ``Tensor.masked_scatter_``.
"""
import sys
import torch
from twinkle.patch import Patch

from swift.dev.utils import get_logger

logger = get_logger()


def _output_clone_hook(module, args, output):
    return output.requires_grad_(True).clone()


def _find_device(args, kwargs):
    for value in list(args) + list(kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value.device
    return None


def _to_device(obj, device):
    if device is None or isinstance(obj, torch.Tensor) and obj.device == device:
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(item, device) for item in obj)
    if isinstance(obj, dict):
        from transformers.modeling_outputs import ModelOutput

        # A ModelOutput is an OrderedDict subclass; the remote forward reads outputs[0] (to_tuple).
        # Rebuilding a plain dict drops integer indexing -> KeyError 0 (M45). Move tensors in place so
        # the ModelOutput type and its tuple order survive the device hop.
        if isinstance(obj, ModelOutput):
            for key in list(obj.keys()):
                obj[key] = _to_device(obj[key], device)
            return obj
        return {key: _to_device(value, device) for key, value in obj.items()}
    return obj


def _output_to_input_device_hook(module, args, kwargs, output):
    return _to_device(output, _find_device(args, kwargs))


def _passthrough_4d(origin):

    def _prepare_4d_causal_attention_mask(attention_mask, *args, **kwargs):
        if attention_mask is not None and attention_mask.ndim == 4:
            return attention_mask
        return origin(attention_mask, *args, **kwargs)

    return _prepare_4d_causal_attention_mask


def _align_devices_forward(origin_forward):

    def forward(self, *args, **kwargs):
        origin_cat = torch.cat
        origin_masked_scatter_ = torch.Tensor.masked_scatter_

        def safe_cat(tensors, dim=0, **cat_kwargs):
            ref_device = None
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor):
                    ref_device = tensor.device
                    break
            if ref_device is None:
                return origin_cat(tensors, dim, **cat_kwargs)
            aligned = [
                t.to(ref_device) if isinstance(t, torch.Tensor) and t.device != ref_device else t for t in tensors
            ]
            return origin_cat(aligned, dim, **cat_kwargs)

        def safe_masked_scatter_(tensor_self, mask, source):
            device = tensor_self.device
            if mask.device != device:
                mask = mask.to(device)
            if source.device != device:
                source = source.to(device)
            return origin_masked_scatter_(tensor_self, mask, source)

        torch.cat = safe_cat
        torch.Tensor.masked_scatter_ = safe_masked_scatter_
        try:
            return origin_forward(self, *args, **kwargs)
        finally:
            torch.cat = origin_cat
            torch.Tensor.masked_scatter_ = origin_masked_scatter_

    return forward


class UnlimitedOCRPatch(Patch):
    """Apply every remote-code fix above to a built ``UnlimitedOCRForCausalLM``; ``unpatch`` reverts."""

    def __init__(self):
        self._handles = []
        self._model_cls = None
        self._origin_forward = None
        self._rswa_module = None
        self._origin_rswa = None

    def __call__(self, module, *args, **kwargs):
        inner = module.model
        self._handles.append(inner.embed_tokens.register_forward_hook(_output_clone_hook))
        for part in (inner.sam_model, getattr(inner, 'vision_model', None), inner.projector, inner):
            if part is not None:
                self._handles.append(part.register_forward_hook(_output_to_input_device_hook, with_kwargs=True))

        sliding_window = getattr(module.config, 'sliding_window_size', None)
        if sliding_window is not None:
            module.config._ring_window = sliding_window
            logger.info('[UnlimitedOCR] R-SWA enabled: ring_window=%d', sliding_window)
            # The decoder's mask helper lives on DeepseekV2Model's module; find it through the MRO.
            for cls in type(inner).__mro__:
                if cls.__name__ == 'DeepseekV2Model':
                    mod = sys.modules[cls.__module__]
                    if not getattr(mod, '_rswa_patched_global', False):
                        self._rswa_module = mod
                        self._origin_rswa = mod._prepare_4d_causal_attention_mask
                        mod._prepare_4d_causal_attention_mask = _passthrough_4d(self._origin_rswa)
                        mod._rswa_patched_global = True
                        logger.info('[UnlimitedOCR] Patched _prepare_4d_causal_attention_mask in %s', cls.__module__)
                    break
        else:
            logger.warning('[UnlimitedOCR] sliding_window_size config not found, R-SWA may not work.')

        # Bare nn.Parameters concatenated inside forward; a forward hook cannot move them.
        try:
            vision_device = next(inner.vision_model.parameters()).device
            inner.image_newline.data = inner.image_newline.data.to(vision_device)
            inner.view_seperator.data = inner.view_seperator.data.to(vision_device)
        except Exception as e:  # noqa: BLE001 -- device fixup must never break the load
            logger.warning('[UnlimitedOCR] Failed to fix parameter device: %s', e)

        devices = {str(p.device) for p in module.parameters() if p.device.type == 'cuda'}
        if len(devices) > 1:
            modeling_module = next((mod for name, mod in sys.modules.items() if 'modeling_unlimitedocr' in name), None)
            model_cls = getattr(modeling_module, 'UnlimitedOCRModel', None) if modeling_module else None
            if model_cls is not None and not getattr(model_cls, '_swift_multi_gpu_patched', False):
                self._model_cls = model_cls
                self._origin_forward = model_cls.forward
                model_cls.forward = _align_devices_forward(self._origin_forward)
                model_cls._swift_multi_gpu_patched = True
                logger.info('[UnlimitedOCR] Multi-GPU patch applied (%d GPUs).', len(devices))
            else:
                logger.warning('[UnlimitedOCR] Multi-GPU deployment failed to apply patch. If an '
                               'inference error occurs, check whether `modeling_unlimitedocr` loaded.')
        return module

    def unpatch(self, module, *args, **kwargs):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        if self._model_cls is not None and self._origin_forward is not None:
            self._model_cls.forward = self._origin_forward
            self._model_cls._swift_multi_gpu_patched = False
            self._model_cls = None
            self._origin_forward = None
        if self._rswa_module is not None and self._origin_rswa is not None:
            self._rswa_module._prepare_4d_causal_attention_mask = self._origin_rswa
            self._rswa_module._rswa_patched_global = False
            self._rswa_module = None
            self._origin_rswa = None
        return module
