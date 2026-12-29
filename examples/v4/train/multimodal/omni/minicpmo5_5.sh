#!/usr/bin/env bash
# Pass extra ms-swift SFT arguments after the output directory.
set -euo pipefail
export USE_SWIFT_V5=0
python - "$@" <<'PYTHON'
import os
import sys

from o55_toolkit import train
from o55_toolkit.training import modes

if len(sys.argv) < 4:
    raise SystemExit("Usage: minicpmo5_5.sh MODEL_DIR MANIFEST OUTPUT_DIR [SFT_OPTIONS...]")
model, manifest, output, *options = sys.argv[1:]
audio, tts = modes()
train("swift", model=model, manifest=manifest, output=output, audio=audio, tts=tts,
      devices=int(os.environ.get("NPROC_PER_NODE", 1)), extra_args=options)
PYTHON
