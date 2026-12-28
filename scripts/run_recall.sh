#!/usr/bin/env bash
# The restricted-recall study on GPT-2 small. Rerun the same command after an interruption: finished work is skipped.
#   bash scripts/run_recall.sh prepare-synthetic                     # token pools, delayed recall and timed edits
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh pilot               # strict one-vector recall and its anchors, validation only
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh access              # every arm of delayed recall under every access rule
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh edits               # every arm of the timed-edit task
#   bash scripts/run_recall.sh prepare-text                          # SQuAD and the counterfactual pairs
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh text                # the three SQuAD variants
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh confirm       # the core arms at every seed, then the test set
#   bash scripts/run_recall.sh report                                # tables and figures from saved predictions, no training
# Four runs fit side by side on one card: GPUS=0,0,0,0. STUDIES="static edits" limits confirm to some studies.
set -euo pipefail
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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

score_test() {  # study, seed. Only reached when every run before it has finished and its epoch is chosen
  local access arm
  while read -r access arm; do
    echo "python -m recall.evaluate --config configs/recall_$1.yaml --access $access --arm $arm --seed $2 --split test"
  done
}

SEEDS=${SEEDS:-17}
STUDIES=${STUDIES:-static edits short_squad}
case ${1:-} in
  prepare-synthetic) python -m recall.data ;;
  prepare-text) python -m recall.text ;;
  pilot) for seed in $SEEDS; do cells static pilot | train_cells static "$seed"; done | python scripts/pool.py ;;
  access) for seed in $SEEDS; do cells static arms | train_cells static "$seed"; done | python scripts/pool.py ;;
  edits) for seed in $SEEDS; do cells edits arms | train_cells edits "$seed"; done | python scripts/pool.py ;;
  text) for seed in $SEEDS; do for study in short_squad short_squad_d2 squad_paragraph; do
          cells $study arms | train_cells $study "$seed"; done; done | python scripts/pool.py ;;
  confirm)
    for seed in $SEEDS; do for study in $STUDIES; do cells "$study" core | train_cells "$study" "$seed"; done; done | python scripts/pool.py
    for seed in $SEEDS; do for study in $STUDIES; do cells "$study" core | score_test "$study" "$seed"; done; done | python scripts/pool.py ;;
  report) python -m recall.analyze ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
