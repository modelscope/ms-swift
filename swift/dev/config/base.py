# Copyright (c) ModelScope Contributors. All rights reserved.
"""The shared base of every dev Config dataclass."""
from __future__ import annotations

from dataclasses import fields


class Config:
    """Records which fields the holder named, so "was this set on purpose?" has one answer.

    Derivations and refusal gates branch on ``_explicit_fields``: a named field stands even when its
    value equals the default, while an untouched default may be derived. The CLI parser records the
    same set from argv (``parse_configs`` overwrites this one with the flags actually spelled, since
    it hands the constructor every owned field, defaults included). A programmatic holder -- recipe,
    example, test runner -- names its fields in the constructor instead, so the recording belongs to
    construction, not to the parser. Without it ``DistributedConfig(mode='local')`` looks untouched
    ('local' IS the field default) and a training entry defaulting to Ray would silently rewrite it.

    ``__new__`` receives the constructor arguments before the dataclass-generated ``__init__`` runs,
    so no Config re-declares or wraps its own ``__init__``. Positional arguments bind by declaration
    order, the order the generated ``__init__`` takes them in. Copies keep the recorded set: deepcopy
    and pickle restore ``__dict__`` over the empty set a bare ``__new__`` records.
    """

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        named = set(kwargs)
        if args:
            named.update(list(cls.__dataclass_fields__)[:len(args)])
        # An InitVar is a constructor parameter but not a Config field, so it is not recorded.
        instance._explicit_fields = named & {field.name for field in fields(cls)}
        return instance