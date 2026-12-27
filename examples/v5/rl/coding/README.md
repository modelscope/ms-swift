# Coding RL: web-page generation with a screenshot reward model

This example trains Qwen/Qwen4-35B-A3B (LoRA) to write runnable web pages from natural-language requirements. The policy writes index.html in a sandbox; at the end of each episode a reward model scores a screenshot of the page, and that score is the GRPO reward. All training runs on the ModelScope-hosted Twinkle Server (the competition platform calls it Tango Server). Your own machine only runs the sandbox, so no local training GPU is needed.

## Preparation

- Install ms-swift and twinkle; the scripts set USE_SWIFT_V5=1 themselves.
- A ModelScope access token, exported as MODELSCOPE_TOKEN (or TWINKLE_API_KEY).
- The scripts connect to https://www.modelscope.cn/twinkle by default. For the international site, export TWINKLE_SERVER_URL=https://www.modelscope.ai/twinkle. The value is the gateway root, without /api/v1.
- Playwright with Chromium on the machine running the scripts, since the sandbox runs there:

  ```bash
  pip install playwright && playwright install chromium
  ```

### Server requirements

The server hosts two resident model slots; the competition's hosted service already has them. For self-hosting, extend server_config.yaml according to the table below; the launch walkthrough is [examples/v5/server](../../server/README.md).

| slot | model | key settings |
| --- | --- | --- |
| policy (trainer + sampler) | `Qwen/Qwen4-35B-A3B` | `train_mode: lora`, `max_r >= 32`, `max_length: 16384`; vLLM sampler with `enable_lora`, `max_lora_rank: 32`, `max_model_len: 16384` |
| reward model | `Qwen/Qwen3.5-4B` | the raw vision-language base (vision tower kept); `task_type: seq_cls`, `num_labels: 1`, `max_num_labels: 1`, `backend: transformers`, `template: {template_cls: Template}`, `train_mode: lora`, `max_r >= 8`, `target_modules: [all-linear]`, `max_length: 16384` |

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
| `coding.sh` | remote GRPO with the screenshot reward (`--sandbox_rewards true`) |
| `score_page.py` | episode-end plugin: screenshot `index.html` in the sandbox, POST it to the served RM |
| `infer.sh` | one-shot generation through the server chat gateway (base or trained LoRA) |

## Troubleshooting

- grad_norm stays 0 every step: trajectories are cut off before scoring, so no row gets a score. Keep the token caps in coding.sh (12288 completion / 16384 trajectory); shrinking them to e.g. 1024 truncates every episode mid-page.
- The screenshot step reports Target crashed: Chromium needs far more address space than the 2 GB sandbox default; keep --sandbox_memory_limit_gb 9999.
- The RM scores good and bad pages almost the same: the preference dataset is too small; raise --pairs and retrain rm.sh.