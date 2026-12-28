# Coding RL: web-page generation with a screenshot reward model

This example trains Qwen/Qwen4-35B-A3B (LoRA) to write runnable web pages from natural-language requirements. The generation side runs the **codex CLI harness** (`--harness codex`): each episode runs `codex exec` in a LocalEnv sandbox session, writing index.html with codex's own file tools against the rollout's responses-protocol endpoint. At the end of each episode a reward model scores a screenshot of the page, and that score is the GRPO reward. All training runs on the ModelScope-hosted Twinkle Server (the competition platform calls it Tango Server). Your own machine runs the sandbox and the codex CLI, so no local training GPU is needed.

## Preparation

- Install ms-swift and twinkle; the scripts set USE_SWIFT_V5=1 themselves.
- A ModelScope access token, exported as MODELSCOPE_TOKEN (or TWINKLE_API_KEY).
- The scripts connect to https://www.modelscope.cn/twinkle by default. For the international site, export TWINKLE_SERVER_URL=https://www.modelscope.ai/twinkle. The value is the gateway root, without /api/v1.
- Playwright with Chromium on the machine running the scripts, since the sandbox runs there:

  ```bash
  pip install playwright && playwright install chromium
  ```

- The codex CLI on the same machine (the harness runs `codex exec` per episode), codex-cli >= 0.172.0:

  ```bash
  npm install -g @openai/codex   # provides the `codex` binary on PATH
  ```

### Server requirements

The server hosts two resident model slots; the competition's hosted service already has them. For self-hosting, extend server_config.yaml according to the table below; the launch walkthrough is [examples/v5/server](../../server/README.md).

| slot | model | key settings |
| --- | --- | --- |
| policy (trainer + sampler) | `Qwen/Qwen4-35B-A3B` | `train_mode: lora`, `max_r >= 32`, `max_length: 131072` (128K), queue `max_input_tokens: 131072`; vLLM sampler with `enable_lora`, `max_lora_rank: 32`, `max_model_len: 131072`. 128K needs VRAM headroom: enlarge sampler TP / lower `max_num_seqs` / tune `gpu_memory_utilization`, and give the trainer `cp_size > 1` (context parallel) and/or offload if 128K activations OOM. If 128K does not fit, lower `MAX_LENGTH` to the largest value that runs and report the bottleneck. |
| reward model | `Qwen/Qwen3.5-4B` | the raw vision-language base (vision tower kept); `task_type: seq_cls`, `num_labels: 1`, `max_num_labels: 1`, `backend: transformers`, `template: {template_cls: Template}`, `train_mode: lora`, `max_r >= 8`, `target_modules: [all-linear]`, `max_length: 16384` (screenshot vision tokens ~4300/page; 16384 is enough, no need to raise) |

## Run in order

```bash
export TWINKLE_SERVER_URL=https://www.modelscope.ai/twinkle
export MODELSCOPE_TOKEN=...   # ModelScope access token

# 1. Prompt dataset. prompts.jsonl ships with 8 rows, so this step is optional; it generates 24
python make_prompts.py

# 2. Reward-model dataset: human aesthetics preference pairs and images, downloaded from ModelScope
python make_rm_data.py --pairs 150

# 3. Train the screenshot reward model (seq_cls regression + LoRA)
bash rm.sh

# 4. GRPO training; the RM screenshot score enters the advantage
bash coding.sh

# 5. Generate pages with the trained policy
ADAPTER=twinkle://<training id>/checkpoint-final bash infer.sh
```

- The preference data in step 2 comes from AI-ModelScope/image-preferences-results (Apache-2.0). Each pair becomes a chosen (label 1.0) and a rejected (label 0.0) row; the images are downloaded from the data-is-better-together/open-image-preferences-v1 mirror on modelscope.cn. A larger --pairs gives the RM a stronger aesthetic signal.
- Step 3 writes its checkpoint to output/rm/<version>/checkpoint-final, and step 4 finds it automatically. You can also set RM_ADAPTER to a local directory or a twinkle:// URI.
- While step 4 runs, watch completions.jsonl and the step logs under output/coding: a non-zero rewards.env means the RM score arrived, and grad_norm > 0 means the reward drives learning.
- KL penalty: coding.sh defaults to `--beta 0` (standard GRPO without a KL penalty; the reward is the screenshot RM env score). **`beta > 0` is also supported** -- it enables the KL reference, which under LoRA reuses the policy base with its adapter disabled (no separate reference weights) and runs through the same long-sequence path as the policy. Set `--beta` to a positive value (e.g. 0.04) to add the KL term; beta=0 is just the recipe default, not a prerequisite for long-sequence runs.
- The training id for step 5 is printed in the step 4 log. Leave ADAPTER empty to generate with the base model, which is useful for comparison.

## Use the trained model

For server-side inference use infer.sh above; no merge is needed. To export standalone HF weights, swift merge merges the adapter into the base on CPU; host RAM must hold the base plus the adapter, which is large for a 35B model:

```bash
export USE_SWIFT_V5=1
swift merge \
    --model Qwen/Qwen4-35B-A3B \
    --adapters output/coding/<version>/checkpoint-final \
    --output_dir output/merged \
    --replace_if_exists true
```

Load output/merged directly with vLLM or transformers.

## Files

| file | role |
| --- | --- |
| `make_prompts.py` | generate the requirement dataset (`prompts.jsonl`) |
| `prompts.jsonl` | 8 ready-to-use requirement rows |
| `make_rm_data.py` | build the RM regression dataset from human aesthetics preference pairs |
| `rm.sh` | remote SFT of the screenshot reward model (seq_cls, LoRA) |
| `coding.sh` | remote GRPO with the codex harness (`--harness codex`) + screenshot reward (`--sandbox_rewards "$(basename "$RM_ADAPTER")"`) |
| `score_page.py` | episode-end plugin: screenshot `index.html` in the sandbox, POST it to the served RM, return the score as the episode's reward vector |
| `infer.sh` | server-side inference, codex harness (`--sampler openai --harness codex`) generation (base or trained LoRA) |

## Troubleshooting

- grad_norm stays 0 every step: trajectories are cut off before scoring, so no row gets a score. Keep the completion cap in coding.sh (COMPLETION_LENGTH default 12288) and the trajectory cap at MAX_LENGTH; shrinking the completion cap to e.g. 1024 truncates every episode mid-page.
- The screenshot step reports Target crashed: Chromium needs far more address space than the 2 GB sandbox default; keep --sandbox_memory_limit_gb 9999.
- The RM scores good and bad pages almost the same: the preference dataset is too small; raise --pairs and retrain rm.sh.
- Episode discarded with "agent did not finish within 1800s": the codex harness CliAgent default timeout (1800s) is too short for a long trajectory. Raise --harness_timeout (coding.sh HARNESS_TIMEOUT default 7200). Under harness --max_turns does not bound the episode (the agent runs its own loop); the bounds are agent exit, --max_trajectory_tokens and --max_length.
- Long trajectory loses early tokens after codex compaction: keep --segment_policy collect (the default 'drop' keeps only the last compaction segment trainable).
- MaxLengthError "Current length of row(...) is larger than the max_length": --segment_policy collect accumulates several compaction segments into one training row, and a long episode's total tokens can exceed max_length. Keep --truncation_strategy left (left truncation drops the earliest segments, keeping the prompt tail and completion; the episode-level RM reward is unaffected). RL rollouts only accept left/delete (right would cut the prompt tail the completion conditions on; split would fork one prompt into two rollout rows); the default None is treated as raise and stops the driver fatally.
- "codex: command not found" or harness build error: install the codex CLI (>= 0.172.0) on PATH; under --harness the only allowed --tools value is sandbox (any other tool plugin is rejected at build time).
- Server OOM at 128K: separate the sampler from the trainer. The sampler KV cache grows with max_model_len -- enlarge sampler TP / lower max_num_seqs / tune gpu_memory_utilization. On the trainer there are three distinct sources: (1) attention -- coding.sh sets `--padding_free true` so the QSA indexer rides the variable-length THD sparse kernel (linear memory); without it the dense SBHD bool-mask softmax is quadratic in sequence length and OOMs around 44K, far below 128K (this also covers the beta>0 KL reference forward). (2) logits -- the vocab-parallel log-softmax is row-chunked in twinkle (64MB/chunk, softmax recomputed in backward), so a long sequence no longer materializes a full-vocab FP32 tensor; this is automatic, no flag needed. (3) activations -- grow linearly with the packed micro-batch tokens; if a long micro-batch still OOMs, add `--recompute_granularity full --recompute_method uniform --recompute_num_layers 1` (trade compute for memory), raise `--gradient_accumulation_steps` to shrink each micro-batch, and/or give the trainer `cp_size > 1`. If 128K still does not fit, lower MAX_LENGTH to the largest runnable value and report which component OOMs at which stage with measured VRAM.
- Backend auto-detection 404 on a freshly started self-hosted server: coding.sh sets `--backend megatron` explicitly. Otherwise the client auto-detects the backend from the server's `get_server_capabilities` route, which deploys last and can return 404 right after server start; the run then keeps the default transformers branch, which rejects the megatron-only `padding_free`/`recompute` knobs. The explicit flag is the authority and removes this timing dependency (on a ready hosted server auto-detection also works).
