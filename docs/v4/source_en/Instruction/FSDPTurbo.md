# FSDPTurbo

`swift fsdpturbo sft` selects the training path by model type. Registered `deepseek_v41` and `qwen3_5_moe` models keep their dedicated SFT plans for full tuning and PEFT LoRA. Other HF models that declare `_no_split_modules` reuse the Swift trainer. `swift fsdpturbo rl` (alias `rlhf`) uses the same shared path.

## Shared trainer (experimental)

Use either the `full` or `lora` array below for SFT, PPO, GRPO or GKD. Select LoRA target layers that exist in your model. Install the paired FSDPTurbo package and an Accelerate version with `fsdp2_prepare_model`. Each process loads the full model before native FSDP2 sharding across all ranks. Launch at least two processes. Additional parallelism, offload, DeepSpeed and a separate `--fsdp` setting are unsupported.

Use completed conversations in `train.jsonl` and prompts in `prompts.jsonl`. For the GRPO example, include `solution` in `math.jsonl` and install `math_verify`. Set `TEACHER` to an independent teacher with the same vocabulary and `REWARD` to a compatible scalar reward model. TRL derives the PPO update count from the dataset size and training epochs.

```bash
export NPROC_PER_NODE=2
model=Qwen/Qwen3-0.6B
common=(--model "$model" --template qwen3 --per_device_train_batch_size 1 --max_steps 2 --bf16 true)
full=(--tuner_type full)
lora=(--tuner_type lora --target_modules q_proj v_proj --lora_rank 4 --lora_alpha 8)

swift fsdpturbo sft "${common[@]}" "${full[@]}" --dataset train.jsonl --output_dir output/full
swift fsdpturbo sft "${common[@]}" "${lora[@]}" --dataset train.jsonl --output_dir output/lora
swift fsdpturbo rl "${common[@]}" "${lora[@]}" --rlhf_type grpo --dataset math.jsonl \
    --reward_funcs accuracy --num_generations 2 --beta 0 --use_vllm false --output_dir output/grpo
swift fsdpturbo rl "${common[@]}" "${full[@]}" --rlhf_type gkd --dataset train.jsonl \
    --teacher_model "$TEACHER" --lmbda 0 --output_dir output/gkd
swift fsdpturbo rl "${common[@]}" "${lora[@]}" --rlhf_type ppo --dataset prompts.jsonl \
    --reward_model "$REWARD" --num_ppo_epochs 1 --num_mini_batches 1 --output_dir output/ppo
```

Swift owns data preparation, rewards, losses and the training loop. Accelerate manages optimizer remapping and saving. FSDPTurbo locates blocks after LoRA injection. PPO shards the policy, critic backbone and score head separately so rollout can call each directly. The GRPO example uses Transformers generation and the GKD example uses offline responses.

## Dedicated SFT plans

The parallelism options below apply to the corresponding dedicated model plans. DeepSeek V4.1 reuses FSDPTurbo's native model and operators and cannot use the shared RLHF path. Specify supported linear targets for LoRA. Full native V4.1 training does not yet support resume or `--save_only_model true`.

### Parallelism and Host Engram

| Argument | Meaning |
| --- | --- |
| `fsdp_size` | Number of FSDP shards |
| `ep_size` | Expert parallel degree |
| `efsdp_size` | FSDP degree for expert parameters |
| `cp_size` | Context parallel degree; native V4.1 uses KV-AllGather |
| `vp_size` | Vocabulary parallel degree; defaults to `ep_size` for native V4.1 and 1 for other models |

Current FSDPTurbo shards Host Engram tables over the VP domain. Native V4.1 keeps the previous EP shard count by default, avoiding a full Host table allocation on every rank after an upgrade.
Set `--vp_size` explicitly to choose VP independently. It must be positive and divide `WORLD_SIZE`.
`--host_pin_memory` controls whether Host table CPU weights are pinned; it inherits `--pin_memory` when omitted.
LoRA training state records the resolved VP degree and requires the same topology on resume.

### Model options

`--model_kwargs` forwards options supported by the current native builder, including `chunk_loss`, `chunk_loss_size`, `head_compute_dtype`, and `ops`.
Operator migrations may replace older fusion switches with `ops`; unsupported options fail before reading weights.
Remove `max_batch_size` from older native JSON configs: batch caches are now managed by the model runtime. Swift still sets sequence capacity from `max_length`.
`vp_size` changes the corresponding sharding domain, not per-device capacity. Model weights, activations, and communication buffers must still fit together.
