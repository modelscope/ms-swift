# FSDPTurbo

`swift fsdpturbo sft` uses an independent FSDPTurbo training backend while reusing Swift SFT arguments, tokenizers, templates, data processing, and PEFT LoRA.
DeepSeek V4.1 uses the native model provided by the paired FSDPTurbo package, which owns the model structure and operators.

## Parallelism and Host Engram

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

## Model options

`--model_kwargs` forwards options supported by the current native builder, including `chunk_loss`, `chunk_loss_size`, `head_compute_dtype`, and `ops`.
Operator migrations may replace older fusion switches with `ops`; unsupported options fail before reading weights.
Remove `max_batch_size` from older native JSON configs: batch caches are now managed by the model runtime. Swift still sets sequence capacity from `max_length`.
`vp_size` changes the corresponding sharding domain, not per-device capacity. Model weights, activations, and communication buffers must still fit together.
