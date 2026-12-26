#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD:$PWD/.twinkle/src:$PWD/.twinkle/twinkle_cs/client/src:$PWD/.twinkle/twinkle_cs/server/src"
export SWIFT_NPU_CI=1 USE_SWIFT_V5=1 OMP_NUM_THREADS=2
npu-smi info
python -m pip install pytest==8.3.2 pytest-timeout==2.4.0

report="$(mktemp)"
trap 'rm -f "$report"' EXIT
python -m pytest -p no:cacheprovider -sv --tb=short --junitxml="$report" \
    tests/v5/feature/sft/test_e2e.py::test_hccl_sft_matches_single_npu
python - "$report" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall('.//testcase')
expected = {f'test_hccl_sft_matches_single_npu[{tuner}]' for tuner in ('full', 'lora')}
if {case.get('name') for case in cases if case.find('skipped') is None} != expected:
    sys.exit('Both Full and LoRA HCCL tests must run')
PY
