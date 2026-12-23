# Copyright (c) ModelScope Contributors. All rights reserved.
"""The harness worker entry the loop's backend launches for every step.

GPU steps run the swift stack, which codes against the installed twinkle, while the harness
itself may ship on a branch ahead of that install. So the entry resolves the ambient twinkle
for the business imports, then appends the branch checkout's package dir to ``twinkle.__path__``:
submodule lookups search the ambient package first, so business modules stay on it, and only
the ones it lacks (``twinkle.harness``) fall through to the branch. Once #443 lands on main
the appended dir is the same checkout and the entry degenerates to the plain worker.
"""
import os
import sys
from pathlib import Path

extra = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if extra:
    import twinkle
    splice = str(Path(extra) / 'twinkle')
    if splice not in twinkle.__path__:
        twinkle.__path__.append(splice)

from twinkle.harness.worker import run  # noqa: E402

run(Path(sys.argv[1]))
