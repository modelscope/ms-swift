#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Use the three checkouts without replacing the image's matched torch/torch_npu pair.
export PYTHONPATH="$PWD:$PWD/.twinkle/src:$PWD/.twinkle/twinkle_cs/client/src:$PWD/.twinkle/twinkle_cs/server/src:$PWD/.mcore-bridge/src"
export SWIFT_NPU_CI=1 USE_SWIFT_V5=1 OMP_NUM_THREADS=2
npu-smi info
python -m pip install pytest-timeout

# The dataset fixtures need a local tokenizer before collection. No pretrained weights are needed.
SWIFT_TEST_MODEL="$(python -c 'from tests.v5.tiny import TinyModel; print(TinyModel.tokenizer_dir())')"
export SWIFT_TEST_MODEL SWIFT_TEST_MODEL_TYPE=qwen2
test -f "$SWIFT_TEST_MODEL/tokenizer.json"

# Exercise the real V5 training and Transformers inference paths on the allocated card.
device_tests=(
    'tests/v5/feature/sft/test_backends.py::test_dev_sft_single_npu[full]'
    'tests/v5/feature/sft/test_backends.py::test_dev_sft_single_npu[lora]'
    tests/v5/infer/test_backends_e2e.py::test_transformers_all_format_samples_n_candidates
    tests/v5/infer/test_backends_e2e.py::test_transformers_all_format_scores_with_callable_reward
    tests/v5/infer/test_backends_e2e.py::test_transformers_dpo_format_pairs_best_against_worst
    tests/v5/infer/test_task_types_e2e.py::test_seq_cls_forward_returns_per_class_logits
    tests/v5/infer/test_task_types_e2e.py::test_embedding_forward_returns_a_plain_vector
    tests/v5/infer/test_task_types_e2e.py::test_reranker_forward_returns_bounded_relevance
)

# Host-side regression checks share the image. Only the first three files are from the V4 suite.
regression_tests=(
    tests/general/test_npu_rng_state.py
    tests/utils/test_npu_optimizer_checkpoint.py
    tests/utils/test_ascend_check_env.py
    tests/v5/component/export/test_export_e2e.py::test_merge_lora_matches_online_peft_and_hand_computed_delta
    tests/v5/component/export/test_export_e2e.py::test_merge_lora_directory_semantics
    tests/v5/component/export/test_export_e2e.py::test_export_cached_dataset_roundtrip
    tests/v5/component/config/test_{npu_model_patch,parallel_layout_guards}.py
    tests/v5/component/dataset/test_{api,dataset_syntax,format_converter,swift_dataset,text_e2e,packing_e2e}.py
    tests/v5/component/dataset/test_{parity,store}.py
    tests/v5/component/processor/test_agent_schema_args.py::test_typed_arguments
    'tests/v5/component/processor/test_template_parity_tools.py::test_tool_schema_renders_like_the_model_jinja[qwen2_5-Qwen/Qwen2.5-0.5B-Instruct]'
    'tests/v5/component/processor/test_template_parity_tools.py::test_tool_call_turn_round_trips_into_the_prompt[qwen2_5-Qwen/Qwen2.5-0.5B-Instruct]'
    tests/v5/component/processor/test_{packing,template_agent_parser,template_messages,tools_split_truncation}.py
    tests/v5/component/processor/test_{system_only_truncation,template_labels_order,template_registry_agent}.py
    tests/v5/component/processor/test_{template_media,loss_scale_strategies}.py
    tests/v5/component/model/test_{hf_config,family_task_types,save_checkpoint_sidecars,adapter_modules_to_save}.py
    tests/v5/component/optimizer/test_{freeze_parameters,freeze_towers,optimizer_config}.py
    tests/v5/component/callback/test_decision_checkpoint.py
    tests/v5/component/loss
    tests/v5/component/metrics
    tests/v5/feature/rl/test_{a1_preference_formula,reward_rules}.py
    tests/v5/infer/test_{cli_parse,emit,pure}.py
)

report="$(mktemp)"
trap 'rm -f "$report"' EXIT
# Use a separate interpreter for each suite. swift.model patches the kernels on first import.
run_suite() {
    .github/ci_pytest.sh -p no:cacheprovider -v -s --tb=short --durations=10 --junitxml="$report" "$@"
    python - "$report" "$@" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall('.//testcase')
skipped = [case.get('name') for case in cases if case.find('skipped') is not None]
if skipped:
    sys.exit(f'Unexpected skips in the single-NPU suite: {skipped}')
required = {node.rsplit('::', 1)[-1] for node in sys.argv[2:] if '::' in node}
names = {case.get('name') for case in cases}
missing = required - names - {name.split('[', 1)[0] for name in names}
if missing:
    sys.exit(f'Missing required cases: {sorted(missing)}')
PY
}
run_suite "${device_tests[@]}"
# The export reference model runs on CPU and cannot use NPU-only RMSNorm.
SWIFT_ENABLE_NPU_MODEL_PATCH=False run_suite "${regression_tests[@]}"
