# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model loading: checkpoint/architecture resolution and the ModelLoader base. Importing this
package registers every built-in model family (each module's @register_model side effect)."""

import importlib
import pkgutil

from .base import (
    MODEL_MAPPING,
    LoaderModelInfo,
    ModelArch,
    ModelLoader,
    build_model_loader,
    family_task_type,
    family_task_types,
    get_model_loader,
    match_model_type,
    match_model_types_by_architectures,
    register_model,
    resolve_family_task_types,
    resolve_loader_cls,
    resolve_model_info,
    resolve_template,
)

# Import every family module for its @register_model side effects. ``base`` is already imported above
# (and carries no registrations); everything else in the package is a family declaration.
for _module in pkgutil.iter_modules(__path__):
    if _module.name != "base" and not _module.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_module.name}")
del _module

__all__ = [
    "MODEL_MAPPING",
    "ModelArch",
    "LoaderModelInfo",
    "ModelLoader",
    "build_model_loader",
    "family_task_type",
    "family_task_types",
    "get_model_loader",
    "match_model_type",
    "match_model_types_by_architectures",
    "register_model",
    "resolve_family_task_types",
    "resolve_loader_cls",
    "resolve_model_info",
    "resolve_template",
]
