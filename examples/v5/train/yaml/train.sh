# v5 YAML-driven SFT: same run as train/lora/train.sh, but every argument lives in sft.yaml.
export USE_SWIFT_V5=1

# The YAML is the first positional argument after the subcommand and expands into the equivalent --flags;
# see the header in sft.yaml for the scalar / list / dict rules. Run from the repository root.
# USE_SWIFT_V5 must be exported in the shell, not in the yaml ENV block: the CLI version is chosen first.
CUDA_VISIBLE_DEVICES=0 \
swift sft examples/v5/train/yaml/sft.yaml
