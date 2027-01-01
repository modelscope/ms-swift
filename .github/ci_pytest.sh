#!/usr/bin/env bash
# CI entry point: run the tier's pytest with the legacy-GPU exclusions applied.
#
# Why this exists: the suite is written for Ampere-and-later boxes. On a V100 (sm70) three
# things are unavailable -- bf16 matmul, flash-attention, and Megatron's Transformer Engine --
# and tests/v5/tiny.py writes bf16 weights, so even small GPU cases die there. The regular
# CI box is a 2x V100, so those cases are excluded by file before collection (--ignore, not
# skip: a skipped file is still collected, and SWIFT_UT_STRICT_SKIP counts whole-file skips
# as failures).
#
# The exclusion is OFF on a modern box, so the full suite still runs there and in the
# periodic local run. The CPU leg (no --gpus, driver too old for the CUDA image) reuses it.
# Override either way with CI_LEGACY_GPU=1 / =0.
#
# The list lives in ci_legacy_ignore.txt next to this script: one repo-relative path per
# line, '#' starts a comment. A line prefixed `deselect:` names a single test node id instead
# of a whole file -- for a CPU file that holds one megatron-importing case. Extend the list
# from the first red run on the legacy box; every entry should name what the box lacks.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
list="$here/ci_legacy_ignore.txt"

legacy="${CI_LEGACY_GPU:-}"
if [ -z "$legacy" ]; then
  # Ask the driver, not the model name: compute capability < 8.0 has no bf16 matmul. A box with no
  # accelerator at all (the CPU leg) lacks at least what a legacy GPU lacks, so it excludes too.
  legacy="$(python - <<'PY'
try:
    import torch
    if torch.cuda.is_available():
        caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
        print(1 if max(c[0] for c in caps) < 8 else 0)
    else:
        npu = getattr(torch, 'npu', None)
        print(0 if npu is not None and npu.is_available() else 1)
except Exception:
    print(1)
PY
)"
fi

args=()
if [ "$legacy" = "1" ]; then
  [ -f "$list" ] || { echo "ci_pytest: legacy GPU but no $list" >&2; exit 1; }
  n=0
  while IFS= read -r line; do
    path="${line%%#*}"
    path="$(echo "$path" | xargs || true)"
    [ -n "$path" ] || continue
    case "$path" in
      deselect:*)
        args+=("--deselect=${path#deselect:}")
        n=$((n + 1))
        continue
        ;;
    esac
    if [ -e "$path" ]; then
      args+=("--ignore=$path")
      n=$((n + 1))
    else
      echo "ci_pytest: ignore entry no longer exists: $path" >&2
    fi
  done < "$list"
  echo "ci_pytest: legacy GPU (sm<8.0) or no accelerator: excluding $n path(s) from $list"
else
  echo "ci_pytest: modern GPU or CI_LEGACY_GPU=0: full suite, no exclusions"
fi

if [ -n "${CI_SELECT_BASE:-}" ]; then
  # Pull-request tier: ci_select.py replaces the positional test tree with the test files the PR
  # touches (or hands back the tree itself when the change is too broad to narrow down).
  mapfile -t selected < <(python .github/ci_select.py --base "$CI_SELECT_BASE")
  if [ "${#selected[@]}" -eq 0 ] || [ -z "${selected[0]}" ]; then
    echo "ci_pytest: ci_select produced no test paths" >&2
    exit 1
  fi
  args=()
  for a in "$@"; do
    case "$a" in tests | tests/*) ;; *) args+=("$a") ;; esac
  done
  set -- "${args[@]}" "${selected[@]}"
  echo "ci_pytest: running ${#selected[@]} selected test path(s)"
fi

exec pytest "${args[@]}" "$@"
