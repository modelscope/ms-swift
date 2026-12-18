# Copyright (c) ModelScope Contributors.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type

if TYPE_CHECKING:
    from .loader import DatasetLoader


@dataclass
class SubsetMeta:
    """One selectable subset of a dataset, and what makes it differ from its siblings.

    ``preprocessor`` and ``split`` are overridable per subset; ``None`` means inherit from the
    owning loader (see ``resolve``).
    """

    subset: str = 'default'
    # Command-line name; defaults to `subset`. Set only when the hub's name is not worth typing.
    name: Optional[str] = None
    # Splits to load; None inherits the loader's.
    split: Optional[List[str]] = None
    # Row preprocessor; None inherits. Sibling subsets may spell the same field differently.
    preprocessor: Optional[Any] = None
    # Column renames; None inherits.
    columns: Optional[Dict[str, str]] = None
    # Exclude from a bulk `all` request: reachable by name, not silently mixed in.
    is_weak_subset: bool = False

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.subset

    def resolve(self, loader_cls: Type['DatasetLoader']) -> 'SubsetMeta':
        """A copy with every inherited (``None``) field filled in from ``loader_cls``.

        A copy, not a mutation: the same object lives on the loader class as a shared attribute,
        so filling it in place would leak one load's resolved values into the next.
        """
        return SubsetMeta(
            subset=self.subset,
            name=self.name,
            split=list(self.split if self.split is not None else loader_cls.split),
            preprocessor=self.preprocessor if self.preprocessor is not None else loader_cls.preprocessor,
            columns=self.columns if self.columns is not None else loader_cls.columns,
            is_weak_subset=self.is_weak_subset,
        )


@dataclass
class DatasetInfo:
    """What one concrete load request resolved to -- the dataset-side ``ModelInfo``.

    Describes *what is being loaded*, not *how*: loading mechanics (``num_proc``,
    ``load_from_cache_file``, ``streaming``, ``strict``) stay keyword arguments on the load call.
    """

    dataset: str = ''
    # Family id once the registry matched; None (unregistered) is the common case, not an error.
    dataset_type: Optional[str] = None
    # 'ms'/'hf' for a hub id, 'path' for a local file, 'repo' for a local snapshot directory.
    source: str = 'ms'
    # Subset names asked for; empty means the loader's default selection.
    subsets: List[str] = field(default_factory=list)
    # Row budget from the `#N` suffix; None for the whole dataset. May exceed the length
    # (oversampling with repeats).
    sample_count: Optional[int] = None
    # Hub revision to pin, when declared or requested.
    revision: Optional[str] = None
