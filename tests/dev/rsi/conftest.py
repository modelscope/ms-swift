# Copyright (c) ModelScope Contributors. All rights reserved.
"""Branch-load contract for the rsi tests: the harness ships on the #443 checkout.

The tests import ``twinkle.harness`` through the same path the loop uses in production --
``RSI_HARNESS_TWINKLE_ROOT`` plus the ``twinkle.__path__.append`` splice. The variable is
set once here (to a checkout sitting next to this repository) so a plain
``pytest tests/dev/rsi`` works without per-shell setup. Once #443 lands on main the
ambient package carries the harness and the variable becomes optional.
"""
import os
from pathlib import Path

os.environ.setdefault('RSI_HARNESS_TWINKLE_ROOT', str(Path(__file__).resolve().parents[4] / 'twinkle-443' / 'src'))

# The same append contract the loop's modules use in production: ambient twinkle keeps priority,
# the branch checkout only answers for the subpackage main lacks (twinkle.harness).
import twinkle  # noqa: E402

_splice = str(Path(os.environ['RSI_HARNESS_TWINKLE_ROOT']) / 'twinkle')
if _splice not in twinkle.__path__:
    twinkle.__path__.append(_splice)

try:
    import twinkle.harness.engine  # noqa: F401,E402
except ImportError as exc:
    raise ImportError('twinkle.harness is not importable (RSI_HARNESS_TWINKLE_ROOT='
                      + os.environ['RSI_HARNESS_TWINKLE_ROOT'] + '); set it to the #443 '
                      'checkout\'s src directory while the harness is not on main') from exc
