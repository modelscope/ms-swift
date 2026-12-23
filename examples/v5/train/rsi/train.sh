# v5 RSI: the self-improvement research loop (audit -> review -> plan -> train -> select ->
# adopt) on one GPU. The active checkpoint is the researcher: it reads the run's contracts
# (swift/dev/recipe/rsi/contracts.txt), writes audit scripts / review / plan / spec JSON into
# the run workspace, and submits harness plans whose steps the harness (twinkle's plan/step
# machinery) verifies before any number reaches the lineage. A training step may save several
# candidate checkpoints (the spec's checkpoint_config save fields decide); each gets an
# independent-dev eval, one select step picks, and adoption re-verifies the three receipts.
# After each adoption the controller scores the adopted checkpoint on the frozen test set.
#
# The harness ships on twinkle's #443 branch, not main yet: name a checkout of that branch's
# src first, e.g.
#   RSI_HARNESS_TWINKLE_ROOT=/path/to/twinkle-443-checkout/src ./train.sh
# (the loop appends it to twinkle.__path__ -- business imports stay on the installed twinkle,
# only the missing twinkle.harness falls through to the branch; unset once #443 lands on main).
#
# Resume: rerun the same command -- the committed lineage (selections/) is authoritative and
# the run continues from the adopted checkpoint, never from --model. Create STOP_REQUESTED in
# the output dir to end the run cleanly between researcher turns.
#
# Cards: --rsi_gpu_slots is the budget every harness GPU step claims. The research engine is a
# native vLLM subprocess with its own card set (--rsi_cuda_visible_devices) -- on a multi-card
# box give it cards outside the step budget; on this one-card example leave it unset and lower
# --rsi_gpu_memory_utilization (the engine idles between turns, so a small KV cache coexists
# with the steps).
#
# Cockpit: the prepare stage's inner harness is pluggable. By default the researcher
# scripts the pool itself. --rsi_cockpit agent hands the stage to the cockpit launcher:
# 'api'-mode tasks author rows through --rsi_data_api_base/--rsi_data_api_model (e.g. a
# Qwen4 endpoint; the key travels only through the RSI_DATA_API_KEY environment variable,
# never into a run file), while 'self'-mode tasks re-stamp rows prepared beforehand and
# need no API. A custom 'pkg.mod:func' cockpit is the extension point for other shapes,
# e.g. offering the agent a list of candidate data sources.
export USE_SWIFT_V5=1

# The loop takes no --dataset: training data comes from --rsi_train_pool, the frozen pool the
# researcher's prepare step reshapes. --rsi_dev_dataset is the frozen held-out set every
# candidate is scored on for selection (a candidate replaces the active checkpoint only when
# the paired dev accuracy does not regress); --rsi_test_dataset is the controller's post-
# adoption panel, never an adoption input. An absent --tuner means full-parameter training
# (the lr defaults to 1e-5), since an adopted checkpoint must be a complete weights directory
# the next generation can load directly. --enable_thinking false keeps thinking-first models
# inside the eval generation budgets; the pool and held-out sets are anchored to this script's
# location so the script works from any CWD.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CUDA_VISIBLE_DEVICES=0 \
swift rsi \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --rsi_train_pool "$SCRIPT_DIR/train_pool.jsonl" \
    --rsi_dev_dataset "$SCRIPT_DIR/dev_mixed.jsonl" \
    --rsi_test_dataset "$SCRIPT_DIR/test_mixed.jsonl" \
    --rsi_max_generations 3 \
    --rsi_max_turns 200 \
    --rsi_gpu_slots 1 \
    --rsi_gpu_memory_utilization 0.25 \
    --enable_thinking false \
    --num_train_epochs 2 \
    --gradient_accumulation_steps 2 \
    --max_length 2048 \
    --output_dir output
