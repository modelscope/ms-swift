# Migrating v4 Distillation to v5

v5 preserves the v4 GKD/GRPO teacher model while making the teacher backend, parallel layout, and multi-teacher routing explicit.

## Parameter mapping

| v4 | v5 | Notes |
|---|---|---|
| `--rlhf_type gkd` | `--rlhf_type gkd` | Full-vocab, top-k, privileged view, and on/off-policy mixing remain available |
| `--rlhf_type opsd` | `--rlhf_type gkd` + `teacher_prompt` / `teacher_images` | Privileged GKD; the k3-only loss is removed |
| `--rlhf_type mopd` | `--rlhf_type gkd` + multiple `teacher_model` + `teacher_tags` | Each sample routes to exactly one teacher; no weighted mixture |
| `teacher_model_server` | `teacher_model` + `teacher_backend=sampler` | Sampler is the default and starts with the training command |
| Full-vocab GKD | Explicit `--teacher_backend model` | Sampler fails fast when `gkd_logits_topk` is unset |
| `gkd_logits_topk=K` | Sampler by default, or explicit model | Sampler prompt logprobs provide the top-K support |
| `teacher_route_key` | `teacher_tag_key` | Defaults to `dataset` |
| Multi-teacher server JSON tags | `--teacher_tags '[["math"],["code"]]'` | Positional with the `teacher_model` list |
| Model-teacher parallelism | `teacher_model_parallel_spec` | P0 requires the effective policy layout; unset means inherit |
| Sampler-teacher parallelism | `teacher_sampler_parallel_spec` | TP/DP only; PP is fixed to 1 |

## Examples

```bash
# Full-vocab GKD
swift rl --rlhf_type gkd --model <student> --teacher_model <teacher> --teacher_backend model

# Top-k sampler teacher with independent TP=4, DP=2
swift rl --rlhf_type gkd --model <student> --teacher_model <teacher> \
  --gkd_logits_topk 64 --teacher_sampler_parallel_spec tp4dp2 \
  --vllm_engine_kwargs '{"max_logprobs":64}'

# GRPO OPD-RL with the default sampler teacher
swift rl --rlhf_type grpo --model <student> --teacher_model <teacher> \
  --teacher_kl_coef 1.0 --orm accuracy --beta 0

# Per-sample multi-teacher routing
swift rl --rlhf_type gkd --model <student> \
  --teacher_model <math_teacher> <code_teacher> \
  --teacher_tags '[["math"],["code"]]' --teacher_tag_key dataset \
  --gkd_logits_topk 64
```

## Contracts

- Teacher and student response token ids must match exactly; a privileged prompt changes only the teacher input.
- Response-framed GKD includes only tokens with `completion_mask != 0`; demonstration/context tokens stay out of the JSD.
- Unknown or missing route tags fail fast; there is no fallback teacher.
- The sampler teacher's `max_model_len` must cover prompt + response + one scoring token.
- The engine max-logprobs limit must be at least `gkd_logits_topk`; remote mode enforces this on the server.
- Remote teacher revision, type, and parallel layout are server-owned. Setting `teacher_model_revision`, `teacher_model_type`, or a teacher parallel spec on the client fails fast.
- Sampler prompt logprobs are pre-temperature: GRPO sampled-token teacher logps require temperature 1.0 or `teacher_backend=model`.
- Dynamic self-teachers use the current synchronized weights. Sampler backends require `async_mode=none` and `parameter_sync_step=1`; GKD also requires `lmbda=1`.
- A self-teacher inferred only from dataset `teacher_prompt` / `teacher_images` keeps the current policy adapter. Explicit same-model teachers retain the v4 LoRA base-view behavior.
- Full-vocab vocab-width mismatches retain v4 behavior: the narrower side copies the wider side's trailing logits.
- GRPO permits a teacher-only run without ORM/PRM rewards.
- `args.json` persists the resolved teacher configuration, including `gkd_logits_topk=None`, model-teacher placement, and dynamic self-teacher flags, so `--load_args` restores the same teacher behavior.

## TrainBench WebUI

The GKD form uses `teacher_backend=sampler` and `gkd_logits_topk=8` as its default valid pair. Select `model` and clear the top-k field for full-vocabulary GKD. The parallelism planner emits `teacher_model_parallel_spec` for model teachers and `teacher_sampler_parallel_spec` for sampler teachers; sampler-teacher dimensions are limited to TP/DP. Self-teachers reuse the policy group for both LoRA and full-parameter training unless teacher adapters are set. GRPO submission accepts a teacher signal without ORM/PRM rewards.

Runnable scripts are under `examples/v5/rl/gkd/` and `examples/v5/rl/grpo/teacher/`.
