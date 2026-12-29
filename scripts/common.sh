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
