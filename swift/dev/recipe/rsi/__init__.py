# Copyright (c) ModelScope Contributors. All rights reserved.
# The self-improvement family: the loop config lives in swift.dev.config; checkpoints holds the
# lineage (identity, adoption, crash recovery); review re-computes the researcher's audit
# numbers; policy runs the native-vLLM research engine subprocess; loop is the researcher's
# six-tool controller; audit_tools implements the CPU step actions and the pool audit; shim
# implements the GPU steps; backend adapts twinkle.harness to this loop; run_rsi seeds the
# run and hands control to the loop. The researcher reads contracts.txt; assembly holds the
# helpers the step scripts share.
#
# This package root stays light: it exposes only the config face. The executable modules
# splice the harness branch into ``twinkle.__path__`` at import, which a stable twinkle
# install cannot satisfy -- importing them here would make the whole family unimportable
# outside a research run. Entries go through the submodules (swift.dev.recipe.rsi.run_rsi).
from __future__ import annotations

from swift.dev.config import RsiConfig

__all__ = ['RsiConfig']
