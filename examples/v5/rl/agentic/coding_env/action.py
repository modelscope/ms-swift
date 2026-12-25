# Copyright (c) ModelScope Contributors. All rights reserved.
"""``run_command`` Action; fields match the tool schema (OpenEnv passes arguments to the constructor)."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class RunCommandAction:
    """Execute ``command`` in the episode workspace (optionally under ``cwd``)."""

    command: str
    cwd: Optional[str] = None
