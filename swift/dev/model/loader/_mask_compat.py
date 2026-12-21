# Copyright (c) ModelScope Contributors. All rights reserved.
"""Adapt mask imports held by external 4.x modeling modules without changing Transformers."""
import inspect
from functools import wraps


def _compat_mask_fn(fn):
    if getattr(fn, '_swift_mask_compat', False):
        return fn
    parameters = inspect.signature(fn).parameters
    if 'inputs_embeds' not in parameters or 'input_embeds' in parameters:
        return fn

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if 'input_embeds' in kwargs:
            if 'inputs_embeds' in kwargs:
                raise TypeError('Ambiguous input_embeds and inputs_embeds')
            kwargs['inputs_embeds'] = kwargs.pop('input_embeds')
        if 'cache_position' not in parameters:
            kwargs.pop('cache_position', None)
        return fn(*args, **kwargs)

    wrapper._swift_mask_compat = True
    return wrapper


def compat_mask_imports(module):
    for name in ('create_causal_mask', 'create_sliding_window_causal_mask'):
        fn = getattr(module, name, None)
        if fn is not None:
            setattr(module, name, _compat_mask_fn(fn))
