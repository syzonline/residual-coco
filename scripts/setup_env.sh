#!/usr/bin/env bash
# Create the Python environment on the GPU server and run the three correctness checks.
#   bash scripts/setup_env.sh
#   TORCH_SPEC=torch==2.7.1 TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash scripts/setup_env.sh
# Pick TORCH_INDEX for the driver shown by nvidia-smi. Set SKIP_VENV=1 to install into the active environment.
set -euo pipefail
cd "$(dirname "$0")/.."
TORCH_SPEC=${TORCH_SPEC:-torch==2.6.0}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}

if [ -z "${SKIP_VENV:-}" ]; then
  [ -d .venv ] || "${PYTHON:-python3}" -m venv .venv      # Python 3.10 to 3.12
  source .venv/bin/activate
fi
pip install --upgrade pip
pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX"
pip install -r requirements.txt
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__)
print("cuda", torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("bf16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
PY
python -m pytest -q tests
