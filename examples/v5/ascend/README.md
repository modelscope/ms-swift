# Qwen3-32B LoRA with FSDP2 on Ascend A2

[Run script](train/qwen3/qwen3_lora_fsdp/train.sh) · [SWIFT v5 NPU guide](../../../docs/v5/source_en/platforms/npu-support.mdx)

This example fine-tunes `Qwen/Qwen3-32B` on one node with eight Ascend 910B3 devices.
It uses native FSDP2, BF16, Flash Attention 2 and sequence packing.

## Before you start

Use a clean training environment with SWIFT installed from this checkout.
The tested setup used Python 3.12, CANN 9.2.0, PyTorch 2.10.0, `torch-npu==2.10.0.post7`,
Transformers 5.14.1, Accelerate 1.16.0, PEFT 0.22.0 and
[Twinkle at 6ee03a4](https://github.com/modelscope/twinkle/tree/6ee03a4e24216b6f9210b94c4e68b24f872067eb).
For Python 3.12, check that `multiprocess==0.70.19` uses the `py312` wheel.
Allow enough host memory to load the model before sharding.

After allocating the devices, make sure `npu-smi` is on `PATH` before starting Python.
Check that the `swift` executable uses the intended interpreter and that the environment
detects NPU and HCCL. Keep the scheduler's device visibility settings.

## Run

From the repository root, run the script once. It starts eight local processes.

```bash
bash examples/v5/ascend/train/qwen3/qwen3_lora_fsdp/train.sh
```

Set `MODEL_PATH` to a local Qwen3-32B directory to override the public model ID.
Set `OUTPUT_DIR` to override `output/ascend/qwen3-32b-fsdp2-a2`.
The dataset remains `swift/self-cognition#1000`. Cache it before an offline run.
Sampling can repeat records. With a maximum length of 1,200 tokens, a full update
holds up to 160 packed sequences (8 devices × 10 per device × 2 microsteps).
The last update in an epoch can be smaller.

Look for the LoRA adapter in `checkpoint-final` under the versioned run directory,
even if training ends before the first periodic save at step 500.
Load the adapter on the same base model. The script sets `save_only_model=true`.

## Validation

With local weights and cached data, one A2 node with eight 910B3 devices completed
two epochs and saved the final adapter. A separate CPU process reloaded it and ran
a single-token forward pass. A fresh online setup, NPU reload, optimizer recovery
and v4/v5 accuracy or performance equivalence remain unverified.
