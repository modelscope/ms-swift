# Copyright (c) ModelScope Contributors. All rights reserved.
from pathlib import Path


def webui_dir() -> Path:
    """Return the sibling TrainBench checkout, accepting the two legacy directory names."""
    root = Path(__file__).resolve().parents[4]
    for name in ('trainbench', 'web-ui-v5', 'ms-webui'):
        candidate = root / name / 'webui'
        if candidate.is_dir():
            return candidate
    return root / 'trainbench' / 'webui'
