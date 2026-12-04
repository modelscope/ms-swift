# Qwen4-MoE Best Practice

[Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B) is a multimodal, ultra-sparse MoE model: a 35B backbone (about 3B activated per token), a ~20B N-gram embedding table and an MTP module, roughly 114GB of bf16 weights in total. Its `model_type` is `qwen4_moe`, and the architecture matches [Qwen3.8-Flash-Next](./Qwen3_8-Flash-Next-Best-Practice.md) (`qwen4_exp`), built on the same three ideas:

- **Gated DeltaNet linear attention**: 30 of the 40 layers use linear attention and the other 10 use full attention (QSA), which cuts attention compute and KV cache cost at long context.
- **Ultra-sparse MoE**: 8 of 256 routed experts are activated per token, plus one shared expert.
- **PLE (Parameter-Layer Expansion) N-gram embedding**: a ~20B-parameter table introduced at layer 2, trading memory for capacity.

The checkpoint natively supports a 1,048,576-token context.

## Environment

```shell
pip install -U ms-swift
pip install -U "transformers>=5.26.0" "qwen_vl_utils>=0.0.14" decord
```

Training with the Megatron backend additionally requires the Megatron-SWIFT dependencies, see [Megatron-SWIFT Quick Start](../Megatron-SWIFT/Quick-start.md).

## Fine-tuning

### transformers backend (FSDP2)

```shell
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --experts_impl grouped_mm \
    --router_aux_loss_coef 1e-3 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --gradient_checkpointing false \
    --attn_impl sdpa \
    --output_dir output/Qwen4-35B-A3B-fsdp2 \
    --fsdp fsdp2
```

Recomputation is configured by `activation_checkpointing` in `swift/config/fsdp2.json`.

Measured at different sequence lengths (8 GPUs, LoRA rank 8, `micro_batch_size=1`, `global_batch_size=8`):

| seq | speed | per-GPU memory |
| --- | --- | --- |
| 2048 | 1.32 s/it | 21.2 GiB |
| 2048, activation checkpointing off \* | 0.96 s/it | 56.1 GiB |
| 4096 | 1.50 s/it | 29.1 GiB |
| 8192 | 2.48 s/it | 46.0 GiB |

<sub>\* `activation_checkpointing: false` in `swift/config/fsdp2.json` (the default is `true`).</sub>

With FSDP2, LoRA training keeps the frozen PLE table in host memory automatically, so it does not occupy VRAM.

Under full fine-tuning the table is sharded like any other weight; `NGRAM_EMBEDDING_CPU_OFFLOAD=1` offloads it to host memory instead, and the table is then frozen and not trained.

### Megatron backend

```shell
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
megatron sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules in_proj out_proj linear_proj linear_qkv \
    --tensor_model_parallel_size 1 \
    --expert_model_parallel_size 8 \
    --pipeline_model_parallel_size 1 \
    --moe_permute_fusion true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --mtp_num_layers 0 \
    --lr 1e-4 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --padding_free false \
    --output_dir output/Qwen4-35B-A3B-megatron
```

Measured under the same conditions:

| seq | speed | per-GPU memory |
| --- | --- | --- |
| 2048 | 1.25 s/it | 21.8 GiB |
| 2048, PLE offload off \* | 1.24 s/it | 59.9 GiB |
| 2048, MTP on † | 1.43 s/it | 23.9 GiB |
| 4096 | 1.36 s/it | 29.4 GiB |
| 8192 | 1.66 s/it | 45.3 GiB |

<sub>\* PLE offload is `NGRAM_EMBEDDING_CPU_OFFLOAD=1`, which moves the ~38 GiB PLE table to host memory; the script above sets it, this row does not.<br>
† MTP means training one extra layer, i.e. `--mtp_num_layers auto` (the default); the script above disables it with `--mtp_num_layers 0`.</sub>

With `NGRAM_EMBEDDING_CPU_OFFLOAD=1` the table is frozen and receives no gradient: LoRA is unaffected, while full fine-tuning would leave this part of the weights untrained.
