#!/usr/bin/env bash
# Build workspace/records/<dataset>/ from the public releases.
#   bash scripts/prepare_data.sh                    # gsm_aug and prosqa
#   bash scripts/prepare_data.sh gsm_original       # fallback protocol, openai/gsm8k main
# An existing Coconut clone under the codebases root is reused when it already holds the JSON files.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
[ $# -gt 0 ] || set -- gsm_aug prosqa

coconut_data() {  # $1 = file that must exist; prints the folder that holds it
  python -c "from config import find_asset; p = find_asset('codebases', 'coconut/data/$1'); print(p.parent if p else '')"
}
for dataset in "$@"; do
  case $dataset in
    gsm_aug) file=gsm_train.json ;;
    prosqa) file=prosqa_train.json ;;
    gsm_original)
      local_copy=$(python -c "from config import find_asset; print(find_asset('datasets', 'gsm8k', 'openai/gsm8k') or '')")
      python data.py gsm_original ${local_copy:+--source "$local_copy"}
      continue ;;
    *) echo "unknown dataset $dataset" >&2; exit 1 ;;
  esac
  source_dir=$(coconut_data "$file")
  if [ -z "$source_dir" ]; then
    clone=$(python -c "from config import WORKSPACE; print(WORKSPACE / 'codebases' / 'coconut')")
    [ -d "$clone" ] || git clone https://github.com/facebookresearch/coconut "$clone"
    if [ "$dataset" = gsm_aug ]; then (cd "$clone" && bash preprocessing/gsm_icot.bash); fi  # needs wget
    source_dir=$clone/data
  fi
  python data.py "$dataset" --source "$source_dir"
done
