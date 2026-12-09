# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from dataclasses import fields


class Config:
    """Records which fields the holder named, so "was this set on purpose?" has one answer.

    A named field stands even when its value equals the default; an untouched default may be
    derived. The CLI parser overwrites the set with the flags actually spelled; programmatic
    holders name fields in the constructor. ``__new__`` records before the dataclass ``__init__``
    runs, so no Config re-declares ``__init__``; deepcopy/pickle keep the recorded set.
    """

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        named = set(kwargs)
        if args:
            named.update(list(cls.__dataclass_fields__)[:len(args)])
        # An InitVar is a constructor parameter but not a Config field, so it is not recorded.
        instance._explicit_fields = named & {field.name for field in fields(cls)}
        return instance
