#!/usr/bin/env bash
# Download base checkpoints into workspace/models unless a shared copy is found.
#   bash scripts/prepare_models.sh                      # Qwen2.5-0.5B
#   bash scripts/prepare_models.sh Qwen2.5-0.5B Qwen2.5-1.5B gpt2
# Behind a firewall, set HF_ENDPOINT to a mirror, or copy the folders in by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
[ $# -gt 0 ] || set -- Qwen2.5-0.5B
for name in "$@"; do
  if python -c "from config import find_model; print('found', find_model('$name'))" 2>/dev/null; then continue; fi
  target=$(python -c "from config import WORKSPACE; print(WORKSPACE / 'models' / '$name')")
  repo=$([ "$name" = gpt2 ] && echo openai-community/gpt2 || echo "Qwen/$name")
  huggingface-cli download "$repo" --local-dir "$target" \
    --include "*.json" "*.safetensors" "merges.txt" "vocab.json" "LICENSE"
done
