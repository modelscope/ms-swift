# Qwen3.6-27B aligned bridge: ms-swift control loop on MindSpeed-MM

This directory is an **example bridge**, not a stock ms-swift recipe and not a
kernel, optimizer, or data-path optimization. It lets the ms-swift v4 training
loop drive a Qwen3.6-27B MindSpeed-MM (MSM) training stack on Ascend NPUs.

The purpose is to compare the two training stacks step-for-step with the same
model, dataset, loss, FSDP2 plan, optimizer, scheduler, and recompute/offload
policy. ms-swift supplies `SftArguments` and the Hugging Face
`Seq2SeqTrainer` control loop; MSM supplies the actual training stack. The
bridge checks the identity of the model, optimizer, and scheduler so the two
sides cannot silently build separate copies.

The effective model, data, batch, loss, FSDP2, and recompute/offload settings
come from an external MSM YAML. **That YAML is not part of this directory.**
This directory also does not ship a model, tokenizer, dataset, or launcher.
Liger is disabled; this example neither requires nor changes Liger.

## Requirements

- Ascend NPU with a working CANN / `torch_npu` installation.
- An ms-swift checkout that contains the v4 CLI and the `SftArguments` API.
- A MindSpeed-MM checkout whose FSDP2 Qwen3.6-27B trainer exposes the
  `Arguments`, `ConfigManager`, and `Trainer` APIs used by this example.
- A `fla_npu` installation that provides the AscendC GDN ops used by MSM.
  The compatibility module registers those ops on `torch.ops.npu` when the
  wheel exposes them through `fla_npu.ops.ascendc._get_direct_op` instead of
  registering them directly. It also drops kwargs that the local op signature
  no longer accepts; see `msm_flanpu_compat.py`.
- A Qwen3.6-27B checkpoint, its tokenizer, and an SFT dataset in a format that
  the chosen MSM YAML can load.
- An MSM YAML that already trains Qwen3.6-27B with FSDP2 on the same setup.
  The bridge was validated with a custom 27B YAML; it has not been validated
  against MSM's stock Qwen3.6-27B example YAML.

## Files

```text
examples/v4/ascend/train/qwen3_6/aligned_bridge/
├── README.md
├── swift_aligned_27b.py      # torchrun entry point
├── aligned_fsdp2.json        # minimal FSDP2 outer config for HF/Accelerate
└── msm_flanpu_compat.py      # fla_npu AscendC op registrations
```

- `swift_aligned_27b.py` builds the MSM trainer, builds the HF trainer around
  it, then runs the HF training loop. The HF dataloader and training-step
  hooks are overridden so that the model, data, loss, optimizer, scheduler,
  and FSDP2 policy all come from MSM.
- `aligned_fsdp2.json` only makes HF/Accelerate recognize FSDP2 and disables
  automatic wrapping. The real FSDP2 wrappers, mixed precision, and
  prefetch settings come from the MSM plan.
- `msm_flanpu_compat.py` is imported after `torch_npu` and before MSM. It is
  needed only for `fla_npu` wheels that expose the AscendC ops as ctypes
  entries rather than registering them on `torch.ops.npu`.

## Environment variables

Required:

| Variable | Meaning |
|---|---|
| `MSM_ROOT` | MindSpeed-MM checkout root. |
| `MSM_CONFIG` | Path to the MSM YAML that defines the run. |
| `MODEL` | Qwen3.6-27B checkpoint path. |
| `DATASET` | SFT dataset path understood by the MSM YAML. |
| `OUTPUT_DIR` | Output directory for the run. |

Optional:

| Variable | Default | Meaning |
|---|---|---|
| `SWIFT_ROOT` | Repo root derived from this file | ms-swift checkout root. |
| `TASK` | `qwen36-27b-aligned` | Run name reported by the Swift side. |
| `FSDP_CONFIG` | This directory's `aligned_fsdp2.json` | Outer fsdp2 config. |
| `SEQ` | `16384` | Sequence length passed to the Swift side. |
| `MBS` | `2` | Per-device micro-batch size. |
| `GA` | `1` | Gradient accumulation steps. |
| `STEPS` | `10` | Number of training iterations. |
| `ALIGNED_TOKENS_PER_STEP` | unset | Optional tokens/step for tokens/s and MFU logging. |
| `ALIGNED_N_PARAM` | unset | Optional LM parameter count for the 6ND MFU approximation. |
| `ALIGNED_DRY_RUN` | `0` | Set to `1` to parse both sides and print settings without training. |
| `ALIGNED_PHASE_DIAG` | `0` | Set to `1` to enable synchronous per-phase timing. |

Behavior that is checked at startup:

- `MBS`, `GA`, and `WORLD_SIZE` are compared with the MSM batch settings.
  The MSM `global_batch_size` must equal `MBS * GA * WORLD_SIZE`.
- `STEPS` is applied to both the HF `max_steps` and the MSM `train_iters`.
- `USE_SWIFT_V5` is forced to `0` because this example uses the v4
  `SftArguments` / `Seq2SeqTrainer` control loop. On current ms-swift main,
  v4 is already the default; the explicit setting documents the requirement.
- The Swift dataloader settings are forced to zero workers and no pinning.
  The effective loader is the one constructed by MSM from `MSM_CONFIG`.

`ALIGNED_TOKENS_PER_STEP` and `ALIGNED_N_PARAM` are optional because tokens
per step depend on the dataset and the collator. If either is unset, step logs
report `null` for `tokens_per_s` and MFU. When both are set, the MFU values are
a 6ND approximation using the 486.354 TFLOPS/card Cube+Vector reference peak
of the validated Ascend 950DT setup, not a framework-reported number.

## Run

Apply this example to an ms-swift checkout, then run under `torchrun` with the
matching Ascend environment. Replace all paths with local paths.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ulimit -l unlimited 2>/dev/null || true
cd /path/to/ms-swift

export MSM_ROOT=/path/to/MindSpeed-MM
export MODEL=/path/to/Qwen3.6-27B
export DATASET=/path/to/dataset.json
export OUTPUT_DIR=/path/to/output
export MSM_CONFIG=/path/to/msm_qwen3_6_27b_fsdp2.yaml

export SEQ=16384 MBS=2 GA=1 STEPS=10 MASTER_PORT=29500
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1

torchrun --nproc_per_node 8 --nnodes 1 --node_rank 0 \
  --master_addr localhost --master_port "$MASTER_PORT" \
  examples/v4/ascend/train/qwen3_6/aligned_bridge/swift_aligned_27b.py
```

`MSM_CONFIG` is opened with `allow_cli_override=False`; Swift command-line
options cannot override the MSM recipe. The bridge overlays the run length
(`STEPS`) and the batch fields that it cross-checks, but the YAML remains the
authority for the model, data, optimizer, scheduler, loss, recompute/offload,
and FSDP2 configuration.

A dry run parses both sides and prints the effective settings without building
either trainer:

```bash
ALIGNED_DRY_RUN=1 torchrun --nproc_per_node 8 --nnodes 1 --node_rank 0 \
  --master_addr localhost --master_port "$MASTER_PORT" \
  examples/v4/ascend/train/qwen3_6/aligned_bridge/swift_aligned_27b.py
```

## Validation scope

The bridge was exercised with Qwen3.6-27B on 8 Ascend NPUs, FSDP2, and a
~40K-token multi-image SFT dataset for 120 steps, with Liger disabled. The run
used an external MSM YAML and the matching `fla_npu` AscendC ops; those
assets are not included here. This is a v4-only example; the v5 CLI is not
supported and no v5 reference implementation is included. Other world sizes,
stock MSM YAMLs, and other MindSpeed-MM versions are not validated.

There is no CPU-only test: the entry point imports `torch_npu`, `fla_npu`, and
MindSpeed-MM at runtime. Syntax can be checked without an NPU:

```bash
python -m py_compile \
  examples/v4/ascend/train/qwen3_6/aligned_bridge/swift_aligned_27b.py \
  examples/v4/ascend/train/qwen3_6/aligned_bridge/msm_flanpu_compat.py
```

## Notes and limitations

- This is not a generic ms-swift feature. It is a Qwen3.6-27B bridge whose
  MSM API expectations are specific to the 27B FSDP2 trainer.
- The bridge does not modify kernels, the optimizer, the data pipeline, or the
  FSDP2 plan. It does not claim a speedup. Any performance comparison must
  come from the external MSM YAML and the actual run, not from this directory.
- Liger is explicitly disabled. This example is not a Liger integration and
  should not be reported as one.
- The companion MSM YAML and any MSM code changes are outside this PR. The
  bridge is intentionally submitted as the ms-swift-side piece only.
- MSM's public Python APIs can change. If a newer MSM checkout renames or
  removes `Arguments`, `ConfigManager`, `Trainer`, or the FSDP2 train-engine
  hooks, update the bridge accordingly.
