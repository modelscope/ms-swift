# Inkling-2-Mini Best Practice

[Inkling-2-Mini](https://modelscope.cn/models/thinkingmachines/Inkling-2-Mini) is the smallest model of
Thinking Machines Lab's Inkling 2 family: 26B total parameters, 5.4B active.

- **Looped core**: layers 6–17 run three passes per token, each pass mixed back through a low-rank gate.
- **Block Attention Residuals**: every 6 layers form a residual block; a layer mixes the completed blocks and
  the current partial block with a learned softmax over depth instead of adding into one residual stream.
- **Hybrid attention**: 20 layers of 1,024-token sliding window plus 4 full-attention layers, with a learned
  relative-position bias and a gated output.
- **MoE**: 128 sigmoid-routed experts, 8 active per token, soft-capped SwiGLU, no shared experts.
- **Release precision**: experts ship as NVFP4/MXFP8 blocks, dequantized to BF16 once before training.

## Environment

```shell
pip install -U ms-swift
pip install -U "transformers>=5.24"
pip install -U "mcore-bridge>=1.7.0" "megatron-core>=0.20"   # Megatron backend
```

## Fine-tuning

### transformers backend (FSDP2)

```shell
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --attn_impl eager \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --fsdp examples/v4/models/inkling2_mini/fsdp2_inkling2.json \
    --max_length 1024 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --output_dir output/inkling2-mini-fsdp2
```

8 GPUs, LoRA rank 8, `micro_batch_size=1`, `global_batch_size=8`:

| Configuration | Speed | Memory per GPU |
| --- | --- | --- |
| FSDP2, seq 1024 | 1.67 s/it | 21.3 GiB |
| FSDP2, seq 2048 | 3.17 s/it | 25.3 GiB |
| FSDP2, seq 4096 | 3.76 s/it | 35.1 GiB |
| FSDP2, seq 8192 | 9.60 s/it | 68.9 GiB |
| FSDP2 off, seq 1024 \* | 1.27 s/it | 59.4 GiB |

<sub>\* Drop `--fsdp examples/v4/models/inkling2_mini/fsdp2_inkling2.json` (8-GPU DDP); other arguments unchanged.</sub>

### Megatron backend (EP8)

```shell
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
megatron sft \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --bf16 true \
    --expert_model_parallel_size 8 \
    --moe_router_load_balancing_type none \
    --bias_activation_fusion false \
    --attention_backend local \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --padding_free true \
    --max_length 1024 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --output_dir output/inkling2-mini-megatron
```

8 GPUs, LoRA rank 8, `global_batch_size=8`:

| Configuration | Speed | Memory per GPU |
| --- | --- | --- |
| EP8, seq 1024 | 10.83 s/it | 33.9 GiB |
| EP8, seq 2048 | 10.21 s/it | 49.7 GiB |
| EP8, seq 4096 | 10.78 s/it | 79.3 GiB |
| EP8, seq 8192 | 13.49 s/it | 144.0 GiB |

<sub>8 GPUs, EP8, LoRA rank 8, `global_batch_size=8`, 8 steady-state steps, `--use_distributed_optimizer false`, text-only input.</sub>
