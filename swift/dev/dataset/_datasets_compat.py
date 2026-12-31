# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import functools
import importlib


def patch_datasets_json_precision() -> None:
    """Default ``datasets`` JSON loaders and ``Json()`` feature decoding to ``precise_float=True`` (#10216)."""
    patched = {}
    for mod_name, attrs in (
        ('datasets.utils.json', ('ujson_loads', )),
        ('datasets.features.features', ('ujson_loads', )),
        ('datasets.packaged_modules.json.json', ('ujson_loads', 'pandas_read_json')),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in attrs:
            fn = getattr(mod, attr, None)
            if fn is None or (isinstance(fn, functools.partial) and (fn.keywords or {}).get('precise_float') is True):
                continue
            setattr(mod, attr, patched.setdefault(id(fn), functools.partial(fn, precise_float=True)))
