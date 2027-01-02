# v5 server: drive client.py to attach + train multi-LoRA adapters and sample them, all
# over HTTP against the twinkle-server started by serve.sh.
export USE_SWIFT_V5=1

# Run serve.sh first (another shell); this script only issues client calls, it loads no weights locally.
# Optional env overrides: TWINKLE_SERVER_URL / TWINKLE_SERVER_TOKEN / TWINKLE_MODEL_ID, TWINKLE_ADAPTER_NAMES
# (LoRA names to train), TWINKLE_MAX_STEPS (optimizer steps per adapter), TWINKLE_DATA_SLICE (dataset rows).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

export TWINKLE_TRUST_REMOTE_CODE=1

# The client imports twinkle_client only; run from a neutral cwd so the repo's `twinkle/` directory
# cannot shadow the installed package.
export TWINKLE_SERVER_URL=${TWINKLE_SERVER_URL:-http://localhost:8000}
export TWINKLE_SERVER_TOKEN=${TWINKLE_SERVER_TOKEN:-EMPTY_TOKEN}
export TWINKLE_MODEL_ID=${TWINKLE_MODEL_ID:-Qwen/Qwen3.5-4B}

# The gateway answers before the training router and sampler pool finish deploying, so an early client call
# gets a 404: wait for the per-model training and sampler healthz endpoints as well.
python - <<'PY'
import os, time, urllib.request
url = os.environ['TWINKLE_SERVER_URL'].rstrip('/')
model = os.environ['TWINKLE_MODEL_ID']

def wait(path, attempts, label):
    for _ in range(attempts):
        try:
            urllib.request.urlopen(url + path, timeout=5)
            print(label, 'ready:', url + path)
            return
        except Exception:
            time.sleep(5)
    raise SystemExit(label + ' not ready at ' + url + path)

# Gateway first.
wait('/api/v1/models', 240, 'gateway')
# Then the training router + sampler pool, which deploy AFTER the gateway is up.
wait('/api/v1/model/' + model + '/healthz', 240, 'training router')
wait('/api/v1/sampler/' + model + '/healthz', 240, 'sampler pool')
PY

cd /tmp
python "${SCRIPT_DIR}/client.py"
