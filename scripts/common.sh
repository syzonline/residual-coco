# Shared by the run scripts. Every step is resumable: rerun the same script after an interruption.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -d .venv ] && source .venv/bin/activate
[ -f "${RC_WORKSPACE:-workspace}/env.sh" ] && source "${RC_WORKSPACE:-workspace}/env.sh"   # settings of this machine, for example RC_SCRATCH

seeds_of() { python -c "from config import load_config; print(*load_config('$1')['seeds'])"; }

train_arms() {  # config, then arms in priority order; all seeds of one arm come before the next arm
  local config=$1 arm seed; shift
  for arm in "$@"; do for seed in $SEEDS; do
    echo "python train.py --config $config --arm $arm --seed $seed"
  done; done | python scripts/pool.py
}

evaluate_arms() {  # config, split, suites, then arms
  local config=$1 split=$2 suites=$3 arm seed; shift 3
  for arm in "$@"; do for seed in $SEEDS; do
    echo "python evaluate.py --config $config --arm $arm --seed $seed --split $split --suite $suites"
  done; done | python scripts/pool.py
}

probe_arms() {  # config, probes, then arms
  local config=$1 probes=$2 arm seed; shift 2
  for arm in "$@"; do for seed in $SEEDS; do
    echo "python diagnostics.py --config $config --arm $arm --seed $seed --probe $probes"
  done; done | python scripts/pool.py
}

prune_arms() {  # config, split, suites and probes that must be complete, then arms
  local config=$1 split=$2 suites=$3 probes=$4 arm seed; shift 4
  for arm in "$@"; do for seed in $SEEDS; do
    python scripts/prune.py --config $config --arm $arm --seed $seed --split $split --suite $suites --probe $probes
  done; done
}

# The recall studies, used by run_recall.sh and run_online.sh

cells() {  # study, key of its config: prints one "access arm" pair per line, in the order of the config
  python -c "from config import load_config; [print(a, m) for a, arms in load_config('configs/recall_$1.yaml')['$2'].items() for m in arms]"
}

train_cells() {  # study, seed. The "access arm" pairs are read from stdin. Trains each one and scores it on validation
  local access arm run
  while read -r access arm; do
    run="--config configs/recall_$1.yaml --access $access --arm $arm --seed $2"
    echo "python -m recall.train $run && python -m recall.evaluate $run --split val"
  done
}

score() {  # study, seed, split. One command per run whose training has finished and whose epoch is chosen
  local access arm
  while read -r access arm; do
    [ -e "${RC_WORKSPACE:-workspace}/runs/recall/$1/$access/$arm/seed$2/selection.json" ] || continue
    echo "python -m recall.evaluate --config configs/recall_$1.yaml --access $access --arm $arm --seed $2 --split $3"
  done
}

fetch() {  # path under the datasets folder, address. Skipped if the file exists in any datasets folder
  python -c "from config import find_asset; raise SystemExit(find_asset('datasets', '$1') is None)" && return
  local target=workspace/datasets/$1
  mkdir -p "$(dirname "$target")"
  curl -fL --retry 3 -o "$target.part" "$2" && mv "$target.part" "$target"
}
