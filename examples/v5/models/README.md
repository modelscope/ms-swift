# v5 model-family examples

Per-family training scripts for the SWIFT **v5** command surface. Each family's `model_type` is
resolved by swift from `--model` (no explicit `--model_type`/`--template` needed) and was verified
against the loader registry in `swift/dev/model/loader/`. Set `USE_SWIFT_V5=1` to use the v5 CLI.
Inference recipes live in [../infer](../infer), not here.

The seven families:

| dir | model | scripts | backend / layout | status |
| --- | --- | --- | --- | --- |
| `hy4_flash/` | `Tencent-Hunyuan/Hy4-Flash` (`MODEL_TYPE=hy_v4_flash_vl` selects `Hy4-Flash-VL` for image/video) | `train.sh` | LoRA SFT (`TUNER=full` for full-parameter), FSDP2 `fsdp${NPROC_TOTAL:-8}` through Ray | ported from frozen main, not executed in v5 |
| `inkling2_mini/` | `thinkingmachines/Inkling-2-Mini` | `dpo.sh`, `fsdp.sh`, `grpo.sh`, `megatron.sh` | LoRA; transformers + FSDP2 `fsdp8`, or Megatron EP8 | reference-only (needs `transformers>=5.24`) |
| `lfm3/` | `LiquidAI/LFM3-1.7B` (`MODEL=LiquidAI/LFM3-VL-2B` selects the VL loader) | `train.sh` | LoRA SFT, single GPU | ported from frozen main, not executed in v5 |
| `muse_glimmer/` | `meta-models/Muse-Glimmer-1.5-30B` (`Muse-Glimmer-30B` is the same family) | `sft.sh`, `grpo.sh` | LoRA, transformers backend; SFT on 2 cards, GRPO standalone (`dp4` trainer + `dp4` vLLM sampler) on 8 | smoke-run with the 1.5-30B checkpoint: LoRA SFT on a mixed text/image/video set, 2 GRPO steps on GSM8K with non-zero advantage |
| `nanbeige/` | `nanbeige/Nanbeige4.3-3B` | `fsdp.sh` | LoRA SFT, single GPU, transformers backend | reference-only (~13.4GiB at `max_length=512`) |
| `qwen4_moe/` | `Qwen/Qwen4-35B-A3B` | `dpo.sh`, `fsdp.sh`, `grpo.sh`, `megatron.sh` | LoRA; transformers + FSDP2 `fsdp8`, or Megatron EP8 | reference-only (35B-A3B not smoke-run) |
| `wemm_video/` | `WeChat-Vision/WeMM-Video-4B` (`2B`/`9B`/`35BA3B` select the same family) | `train.sh` | LoRA SFT, transformers backend, single GPU (image/audio/video/video-audio) | smoke-run with the 2B checkpoint: 2 LoRA steps on a mixed text/image/audio/video-audio set |

Conventions used across these scripts:

- **Backend.** The transformers backend is the default; `inkling2_mini/megatron.sh` and
  `qwen4_moe/megatron.sh` pass `--backend megatron` with expert parallelism. Both need an
  mcore-bridge build registering the family (`inkling2_loop`, and the `qwen4_moe` -> `qwen4_exp`
  alias); the headers state the prerequisite.
- **Width.** Multi-GPU scripts declare `--parallel_spec fsdp8` and run through Ray: join every node
  to one cluster, then run the command ONCE on the head. `hy4_flash/train.sh` takes the cluster-wide
  trainer width from `NPROC_TOTAL`, not a per-node count. `muse_glimmer/sft.sh` omits `--parallel_spec`
  on purpose: without one the trainer takes every visible card, which on a single 2-card node is dp2.
- **Attention.** It is a per-family requirement, not a free choice: `inkling2_mini` must use
  `--attn_impl eager` (the looped sliding attention builds a 4D mask, so packing/padding_free are
  rejected); `nanbeige` and `qwen4_moe` use `--attn_impl sdpa`; `lfm3` uses `flash_attention_2`;
  the Megatron scripts use `--attn_impl local`. `muse_glimmer` uses `sdpa` to stay dependency-free
  and also accepts `flash_attention_2`.
- **Frozen state.** `qwen4_moe` keeps the PLE n-gram table frozen on host memory and auto-excludes
  the QSA indexer from `all-linear`; `nanbeige`'s looped decoder runs with the KV cache disabled
  (`use_cache=false` in the released config, restored by the loader after load).
- **"reference-only"** means the exact flag set was parsed and its `model_type` verified against the
  loader, but the run was not smoke-executed here. The header of each such script states the
  prerequisites -- notably `grpo.sh` of both MoE families needs a vLLM build registering the
  architecture (`Inkling2Loop`, `Qwen4Moe`), since rollout decoding happens inside vLLM.
