# Copyright (c) ModelScope Contributors. All rights reserved.
"""The dev-only half of ``tiny.py``: builds through a subclass of the registered family loader, so
the family's hooks keep running under the tiny sizes; plugs in as ``TinyModel.build(builder=...)``."""

from __future__ import annotations

from transformers import PretrainedConfig
from typing import Any, Dict, Optional, Type

from swift.dev.model.loader import LoaderModelInfo, ModelLoader, get_model_loader
from tests.v5.tiny import Builder


def _truncate_per_layer(config: PretrainedConfig, old_layers: int, new_layers: int) -> None:
    """Cut every list as long as the ORIGINAL layer count (per-layer lists like ``layer_types``,
    whose length is validated at save time); the leading slice keeps the family's interleave pattern."""
    for key, value in vars(config).items():
        if isinstance(value, list) and len(value) == old_layers:
            setattr(config, key, value[:new_layers])


def shrink(config: PretrainedConfig, dims: Dict[str, Any]) -> PretrainedConfig:
    """Overwrite size fields on ``config`` and every sub-config, writing only fields the config
    already has (``num_experts`` must not be grafted onto a dense config; a vision tower has no
    ``vocab_size``)."""
    old_layers = getattr(config, 'num_hidden_layers', None)
    # Heterogeneity configs expose some fields only per layer; reading them globally raises
    # AmbiguousGlobalPerLayerAttributeError. They have no single global value to shrink.
    per_layer = set(getattr(config, 'per_layer_attributes', ()) or ())
    for key, value in dims.items():
        if key in per_layer:
            continue
        if not hasattr(config, key):
            continue
        # Derived read-only properties (e.g. an audio tower's hidden_size computed from other
        # fields) have no setter; writing them raises. They resize via their own underlying fields.
        prop = getattr(type(config), key, None)
        if isinstance(prop, property) and prop.fset is None:
            continue
        setattr(config, key, value)
    new_layers = getattr(config, 'num_hidden_layers', None)
    if old_layers and new_layers and new_layers < old_layers:
        _truncate_per_layer(config, old_layers, new_layers)
    for value in vars(config).values():
        if isinstance(value, PretrainedConfig):
            shrink(value, dims)
    return config


def tiny_loader_cls(model_type: str, dims: Dict[str, Any]) -> Type[ModelLoader]:
    """The registered loader for ``model_type``, subclassed: ``build_config`` shrinks the resolved
    config and ``build_model`` swaps ``from_pretrained`` for ``from_config`` (no weights on disk)."""
    base = get_model_loader(model_type)

    class TinyLoader(base):

        def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
            return shrink(super().build_config(model_dir, **kwargs), dims)

        def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs):
            model_cls = self.resolve_model_cls(config)
            # transformers 5.x may expose only the private ``_from_config``; fall back to it.
            factory = model_cls.from_config if hasattr(model_cls, 'from_config') else model_cls._from_config
            # auto_map survives on a natively resolved config; forcing remote code there imports the
            # checkpoint's own modeling file, which may target a newer transformers than the native class.
            remote = any(
                getattr(m, '__module__', '').startswith('transformers_modules') for m in (type(config), model_cls))
            if remote:
                kwargs.setdefault('trust_remote_code', True)
            return factory(config, **kwargs)

    TinyLoader.__name__ = f'Tiny{base.__name__}'
    TinyLoader.__qualname__ = TinyLoader.__name__
    return TinyLoader


def loader_builder(model_type: str) -> Builder:
    """A :data:`~tests.v5.tiny.Builder` that walks the real load sequence -- config, processor,
    model, each through the family's hooks -- with the architecture shrunk."""

    def _build(snapshot_dir: str, dims: Dict[str, Any]):
        model_info = LoaderModelInfo(model_type=model_type, model_dir=snapshot_dir, torch_dtype=dims.get('dtype'))
        loader = tiny_loader_cls(model_type, dims)(model_info)
        config = loader.process_config(loader.build_config(snapshot_dir))
        # The real load sequence runs the raw-load fixups between process_config and build_model;
        # skipping them leaves 5.x's injected rope_scaling default in place for 4.x remote code.
        loader.postprocess_load_config(
            config, torch_dtype=dims.get('dtype'), trust_remote_code=bool(loader.trust_remote_code))
        processor = loader.build_processor(snapshot_dir, config)
        return loader.process_model(loader.build_model(snapshot_dir, config, processor))

    return _build


#: Layer counts only -- a VL tower wires out_hidden_size / mrope geometry to the text config, so
#: shrinking anything but the depth desyncs the two sub-configs.
_VL_DIMS: Dict[str, Any] = {'num_hidden_layers': 2, 'depth': 2, 'fullatt_block_indexes': [1]}


def _copy_additional_saved_files(model_type: str, model_id: str, dest: str) -> None:
    """Fetch the family's ``additional_saved_files`` beside the tiny weights: some families load a
    non-weight file unconditionally (e.g. Omni's ``spk_dict.pt``) and are not loadable without it."""
    import os
    import shutil
    from modelscope import snapshot_download

    extras = list(getattr(get_model_loader(model_type), 'additional_saved_files', []) or [])
    if not extras:
        return
    src = snapshot_download(model_id, allow_patterns=extras)
    for name in extras:
        found = os.path.join(src, name)
        if os.path.exists(found):
            shutil.copy(found, os.path.join(dest, name))


def build_tiny_multimodal(
    dest: str,
    model_type: str = 'qwen2_5_vl',
    model_id: str = 'Qwen/Qwen2.5-VL-3B-Instruct',
    dims: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a tiny VL checkpoint (random weights) through its own family loader, shrinking only
    the layer counts; the processor (image processor included) is saved so the template can encode
    images."""
    import torch

    from tests.v5.tiny import TinyModel

    _dims = {'dtype': torch.bfloat16, **_VL_DIMS, **(dims or {})}
    snapshot = TinyModel.tokenizer_dir(model_id)
    loader = tiny_loader_cls(model_type, _dims)(
        LoaderModelInfo(model_type=model_type, model_dir=snapshot, torch_dtype=torch.bfloat16))
    config = loader.process_config(loader.build_config(snapshot))
    loader.postprocess_load_config(
        config, torch_dtype=torch.bfloat16, trust_remote_code=bool(loader.trust_remote_code))
    processor = loader.build_processor(snapshot, config)
    model = loader.process_model(loader.build_model(snapshot, config, processor, torch_dtype=torch.bfloat16))
    model.save_pretrained(dest)
    processor.save_pretrained(dest)
    _copy_additional_saved_files(model_type, model_id, dest)
    return str(dest)
