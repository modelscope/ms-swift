#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Prefer both checkouts over the bundled Swift without replacing the image's torch/torch_npu pair.
export PYTHONPATH="$PWD:$PWD/.twinkle/src:$PWD/.twinkle/twinkle_cs/client/src:$PWD/.twinkle/twinkle_cs/server/src"
export SWIFT_NPU_CI=1 USE_SWIFT_V5=1 OMP_NUM_THREADS=2
npu-smi info
python -m pip install pytest-timeout
report="$(mktemp)"
trap 'rm -f "$report"' EXIT
.github/ci_pytest.sh -sv tests/v5/feature/sft/test_backends.py::test_dev_sft_single_npu --junitxml="$report"
python - "$report" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall('.//testcase')
if len(cases) != 1 or cases[0].get('name') != 'test_dev_sft_single_npu' or cases[0].find('skipped') is not None:
    sys.exit('Required single-NPU SFT test did not run')
PY
