# v5 server: start the twinkle-server that hosts a swift-loaded, multi-LoRA trainable
# model + a vLLM sampler, driven directly (v5 has no `swift server` command).
export USE_SWIFT_V5=1

# server_config.yaml defines what is deployed (server + model + sampler + processor apps); its model app loads
# the model through ms-swift, so ms-swift must be installed (`pip install -e .`). The launcher only attaches to
# an existing Ray cluster, so this script starts one first. Blocks in the foreground until Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")"

export TWINKLE_TRUST_REMOTE_CODE=1

# 2 GPUs by default: 1 for the model app, 1 for the vLLM sampler (device_group ranks in the YAML).
# Override the cards with GPUS=.
GPUS=${GPUS:-0,1}
RAY_PORT=${RAY_PORT:-6379}
RAY_ADDRESS=127.0.0.1:${RAY_PORT}

# Fail fast with a clear message if the toolchain or swift loader is missing.
command -v ray >/dev/null 2>&1 || { echo 'ray not installed; install server deps first' >&2; exit 1; }
command -v twinkle-server >/dev/null 2>&1 || { echo 'twinkle-server not installed; from the twinkle repo run: pip install -e . && pip install -e twinkle_cs/client && pip install -e twinkle_cs/server (the twinkle-client/twinkle-server split packages are not on PyPI, so the ms-swift [client,server] extras cannot resolve them from an index)' >&2; exit 1; }
python -c 'import swift.dev.model.loader' >/dev/null 2>&1 \
  || { echo 'ms-swift not importable; from the ms-swift root run: pip install -e .' >&2; exit 1; }

if ! ray status --address="${RAY_ADDRESS}" >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES=${GPUS} ray start \
    --head \
    --port="${RAY_PORT}" \
    --num-gpus=2 \
    --include-dashboard=false \
    --disable-usage-stats
fi

twinkle-server check-config -c server_config.yaml
exec twinkle-server launch -c server_config.yaml
