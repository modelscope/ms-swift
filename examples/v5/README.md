# SWIFT v5 Examples

Runnable, smoke-tested scaffolds for the SWIFT **v5** command surface. Every script here is a real
scaffold (a genuine training / inference / export run you can shrink for a smoke test), not a placeholder.

## The v5 command surface

v4 remains the **default** CLI. Set `USE_SWIFT_V5=1` to route `swift <cmd>` to the dev CLI
(`swift.dev.cli.*`); `USE_SWIFT_V5=0` explicitly selects the v4 CLI. The v4 examples live under `examples/v4/`.
Every shell script in this tree sets `USE_SWIFT_V5=1`, so scripts run as-is:

```shell
bash examples/v5/train/lora/train.sh
```

The v5 commands are:

| command | purpose |
| --- | --- |
| `swift pt` | continued pre-training |
| `swift sft` | supervised fine-tuning (all task types, all tuners, all backends) |
| `swift rl` | RLHF / RL (`rlhf` is a kept alias): dpo, kto, cpo, orpo, simpo, rm, ppo, grpo, gkd, rft |
| `swift infer` | offline batch inference, interactive TUI, rollout + sampling (the old `sample` is folded in) |
| `swift deploy` | serve a model as an OpenAI endpoint (twinkle-server on Ray Serve) |
| `swift export` | quantize / push_to_hub / cached_dataset / mcore convert / chained merge |
| `swift merge` | standalone LoRA merge (`export --merge_lora true` is the chained form) |
| `swift eval` | EvalScope benchmarks (in-process sampler, or a deployed URL) |

Notes on the v5 surface that differ from 4.x:

- **No `app` command** (removed) and **no `lmdeploy`** sampler.
- **No separate `megatron` command** — Megatron is a backend flag: `swift sft --backend megatron`.
- **Tuners** are exactly `lora`, `trainable_tokens` (plus `full`). There is **no qlora / dora / rslora /
  adalora / boft / ...**. GaLore, Liger and Muon are optimizer / kernel knobs on the training config, not tuners.
- **Task types** are `causal_lm`, `seq_cls`, `embedding`, `reranker`, `generative_reranker`.
- **Quant methods** are `awq`, `gptq`, `gptq_v2`, `bnb`, `hqq`, `eetq`, `quanto`, `fp8`.
- **`rlhf_type`** set is `dpo / orpo / simpo / kto / cpo / rm / ppo / grpo / gkd / rft`.
  The online family (`grpo / ppo / rft / gkd`) uses a sampler engine (vLLM or SGLang; remote mode currently uses vLLM).

By default models are downloaded from ModelScope. To use HuggingFace instead add `--use_hf true` to any command.

Training (`pt` / `sft` / `rl`) defaults to `--mode ray`: this process is the driver and the trainers are Ray
actors, sized by `--parallel_spec dpN` (its axes multiply to the rank count; without a spec, `NPROC_PER_NODE`, else the visible devices). The `torchrun` examples
opt out with an explicit `--mode local`; every backend, `--backend megatron` included, shares that default.

## Directory layout

```
examples/
  infer/     vllm/ sglang/ transformers/ agentic/ dataset/ sample/ embedding/ grounding/
             reranker/ reward_model/ plugin/
  deploy/    vllm/ sglang/ embedding/ reranker/ reward_model/ seq_cls/ lora/ code/
             (each server dir ships a deploy.sh + client.py)
  eval/      eval.sh  eval_lora.sh  eval_url/  vlm/  train_eval/
  export/    awq/ gptq/ gptq_v2/ bnb/ hqq/ eetq/ quanto/ fp8/  merge/  push_to_hub/
             convert/ (mcore <-> hf)  cached_dataset/
  train/     lora/ full/ trainable_tokens/ pretrain/ embedding/ reranker/ seq_cls/
             reward_model/ multi-modal/ multimodal_embedding/ liger/ muon/ galore/ packing/
             padding_free/ flash_attention_3/ early_stop/ think_model/ base_to_chat/ streaming/
             agentic/ sequence_parallel/ plugins/ custom/ cached_dataset/ megatron/ code/ yaml/
             multi-gpu/(torchrun,ray)  multi-node/(torchrun,ray)  data/
  rl/        grpo/ ppo/ dpo/ kto/ orpo/ cpo/ simpo/ rm/ rft/ gkd/ agentic/  data/
             grpo/teacher/{opd_rl,rlsd,sdar,self_teacher,no_reward_only_teacher}.sh
             gkd/{gkd_topk_sampler,gkd_privileged,gkd_multi_teacher,gkd_self_teacher}.sh
  models/    per-model train.sh + infer.sh (model_type verified against the loader registry)
  server/    twinkle server-client multi-LoRA cookbook
  notebook/  Jupyter walkthroughs (kept as-is)
  ascend/    NPU examples — kept outside the v5 tree, blocked on kernel support (see below)
```

## Distillation examples

- `rl/gkd/gkd.sh` and `rl/gkd/gkd.py`: full-vocabulary GKD with a model teacher.
- `rl/gkd/gkd_topk_sampler.sh`: sampler teacher with top-k logprobs and an independent TP/DP layout.
- `rl/gkd/gkd_privileged.sh`: privileged teacher prompt/image inputs.
- `rl/gkd/gkd_multi_teacher.sh`: per-sample routing with `teacher_tags`.
- `rl/gkd/gkd_self_teacher.sh`: frozen self-teacher for full-parameter GKD.
- `rl/grpo/teacher/`: OPD-RL, RLSD, SDAR, self-teacher and teacher-only GRPO variants.

OPSD and MOPD are migrated to GKD rather than kept as separate `rl_type` values. See the [distillation migration guide](../../docs/v5/source_en/get-started/migration.mdx#distillation-migration) for usage changes.

## Refactor status

The v5 target tree is now fully authored. Every directory below ships real, header-documented scaffolds;
the ones marked *(smoke-verified)* were run end-to-end on this box, the rest are *reference-only* with the
exact reason (large / gated / uncached model, missing engine, or hardware) stated in their script header.

**Component-level Python twins** — every `train/` and `rl/` algorithm dir also ships a
`.py` next to its `.sh` (41 scripts): same knob values as typed `Config` objects, all in `mode='ray'`,
with the recipe's training loop written out in the file (assembly via the recipe's public builders,
engineering scaffolds like resume/eval/EMA trimmed, every algorithmic step kept and commented). Each
header carries a `STATUS:` line — `SMOKE-VERIFIED` (bounded shrink run) or `REFERENCE-ONLY` (seams
signature-verified, not run). Start with [train/lora/train.py](train/lora/train.py),
[rl/grpo/grpo.py](rl/grpo/grpo.py), [rl/dpo/dpo.py](rl/dpo/dpo.py).

- **train** *(31 v5 scripts)*: `lora`, `full`, `trainable_tokens`, `pretrain`, `embedding`,
  `reranker`, `seq_cls`, `reward_model`, `multi-modal`, `multimodal_embedding`, `liger`, `muon`, `galore`,
  `packing`, `padding_free`, `flash_attention_3`, `early_stop`, `think_model`, `base_to_chat`, `streaming`,
  `agentic`, `sequence_parallel`, `plugins`, `custom`, `cached_dataset`, `megatron/{tp_pp,moe}`,
  `multi-gpu/{torchrun,ray}`, `multi-node/{torchrun,ray}`, `code`, `yaml`.
- **rl** *(19 v5 scripts)*: `grpo` (+ `external`/`internal` multi-controller), `ppo`, `dpo`, `kto`, `orpo`,
  `cpo`, `simpo`, `rm`, `rft`, `gkd`, `agentic`.
- **infer** *(11 v5 scripts)*: `transformers`, `vllm`, `sglang`, `agentic`, `dataset`, `sample`,
  `embedding`, `grounding`, `reranker`, `reward_model`, `plugin`.
- **deploy** *(8 server dirs, each `deploy.sh` + `client.py`)*: `vllm`, `sglang`, `embedding`, `reranker`,
  `reward_model`, `seq_cls`, `lora`, `code`. See [deploy/README.md](deploy/README.md).
- **export** *(12 v5 scripts)*: `awq`, `gptq`, `gptq_v2`, `bnb`, `hqq`, `eetq`, `quanto`, `fp8`, `merge`,
  `push_to_hub`, `convert` (mcore ↔ hf), `cached_dataset`.
- **eval**: `eval.sh`, `eval_lora.sh`, `eval_url/`, `vlm/`, `train_eval/`.
- **models** *(6 v5 target families)*: `qwen3_5` *(smoke-verified multimodal SFT)*, `qwen3_next`,
  `deepseek`, `qwen3_tts`, `gemma4`, `gpt_oss` — each a `train.sh` + `infer.sh` with `model_type`
  verified against the loader registry. See [models/README.md](models/README.md).
- **server**: the twinkle server-client multi-LoRA cookbook *(e2e-verified: two named adapters trained and
  sampled off one base)*. See [server/README.md](server/README.md).

The v4 (legacy) examples live under `examples/v4/`, migrated from the `main` branch. They keep the
explicit `USE_SWIFT_V5=0` setting so their routing remains clear even though v4 is now the default.

### device (NPU / XPU)

`device/npu` and `device/xpu` have no production code path in `swift/dev` today (only test skips), so they
are **blocked on kernel support** and intentionally not part of this tree yet. The existing `examples/v4/ascend/`
scripts are preserved unchanged, outside the v5 layout, until the kernel work lands.
