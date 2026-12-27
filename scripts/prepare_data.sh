#!/usr/bin/env bash
# Build workspace/records/gsm_aug/ from the public Coconut release.
#   bash scripts/prepare_data.sh gsm_aug
# An existing Coconut clone under the codebases root is reused when it already holds the JSON files.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
[ "${1:-gsm_aug}" = gsm_aug ] || { echo "unknown dataset $1" >&2; exit 1; }
source_dir=$(python -c "from config import find_asset; p = find_asset('codebases', 'coconut/data/gsm_train.json'); print(p.parent if p else '')")
if [ -z "$source_dir" ]; then
  clone=$(python -c "from config import WORKSPACE; print(WORKSPACE / 'codebases' / 'coconut')")
  [ -d "$clone" ] || git clone https://github.com/facebookresearch/coconut "$clone"
  (cd "$clone" && bash preprocessing/gsm_icot.bash)   # needs wget
  source_dir=$clone/data
fi
python data.py gsm_aug --source "$source_dir"
