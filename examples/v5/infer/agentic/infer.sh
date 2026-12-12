# v5 interactive tool-calling agent (multi-turn) on multiple GPUs.
export USE_SWIFT_V5=1

# No --dataset => the REPL opens. --tools sandbox exposes run_command / write_file / read_file and requires
# --max_turns; --max_trajectory_tokens caps the whole tool loop. --sandbox_template would switch the local
# sandbox to a microVM. The REPL allows tensor parallelism (--vllm_tensor_parallel_size) but not dp>1.
#
# Layout (tp2, REPL drives one worker): [0][1] = one vLLM engine | [2][3] left unused (no replica count written)
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm \
    --vllm_tensor_parallel_size 2 \
    --tools sandbox \
    --max_turns 8 \
    --max_trajectory_tokens 8192 \
    --max_new_tokens 2048 \
    --temperature 0.7
