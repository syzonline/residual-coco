#!/usr/bin/env bash
# The restricted-recall study on GPT-2 small. Rerun the same command after an interruption: finished work is skipped.
#   bash scripts/run_recall.sh prepare-synthetic                     # token pools, delayed recall, timed edits, several changes in a row
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh pilot               # one-vector recall without the shared start, validation only
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh start         # the shared warm-up of the synthetic tasks, one run per seed
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh access              # every arm of delayed recall under every access rule
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh fixed               # C and R on delayed recall: two or six slots only, or nine epochs
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh own                 # C and R on delayed recall, each with its own warm-up
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh edits               # every arm of the timed-edit task
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh series              # every arm of the task with 1 to 5 changes in a row
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh series_again        # C and R on it, trained with more changes to one and the same fact
#   bash scripts/run_recall.sh prepare-text                          # SQuAD and the counterfactual pairs
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh text                # the three SQuAD variants
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh confirm       # the core arms at every seed, then the test set
#   GPUS=0 SEEDS="17" bash scripts/run_recall.sh test                # every finished run of STUDIES on the test set
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh parts         # delayed recall: what a slot passes on and what it adds
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh removal       # several changes: does an update remove the value that it replaces?
#   SEEDS="17" bash scripts/run_recall.sh costs                      # time and memory of single documents, on a GPU that does nothing else
#   bash scripts/run_recall.sh report                                # tables and figures from saved predictions, no training
# Four runs fit side by side on one card: GPUS=0,0,0,0. STUDIES="static edits" limits confirm, test and costs to some studies,
# and STUDIES="series series_again" does them for the changes in a row.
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

SEEDS=${SEEDS:-17}
STUDIES=${STUDIES:-static edits short_squad}
case ${1:-} in
  prepare-synthetic) python -m recall.data ;;
  prepare-text)
    for part in train dev; do fetch squad/$part-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/$part-v1.1.json; done
    for part in train dev test; do   # optional: without these files only the counterfactual pairs are missing
      fetch faithfulness-qa/faithfulness_qa_squad_$part.jsonl \
        "${HF_ENDPOINT:-https://huggingface.co}/datasets/Laurie/faithfulness-qa-dataset/resolve/main/data/faithfulness_qa_squad_$part.jsonl" || true
    done
    python -m recall.text ;;
  pilot) for seed in $SEEDS; do cells static_pretrained arms | train_cells static_pretrained "$seed"; done | python scripts/pool.py ;;
  start) for seed in $SEEDS; do echo "python -m recall.warmup --config configs/recall_static.yaml --seed $seed"; done | python scripts/pool.py ;;
  access) for seed in $SEEDS; do cells static arms | train_cells static "$seed"; done | python scripts/pool.py ;;
  fixed) for seed in $SEEDS; do for study in static_k2 static_k6 static_long; do cells $study arms | train_cells $study "$seed"; done; done | python scripts/pool.py ;;
  own) for seed in $SEEDS; do cells static_own arms | while read -r _ arm; do
         echo "python -m recall.warmup --config configs/recall_static_own.yaml --seed $seed --arm $arm"; done; done | python scripts/pool.py
       for seed in $SEEDS; do cells static_own arms | train_cells static_own "$seed"; done | python scripts/pool.py ;;
  edits|series|series_again) for seed in $SEEDS; do cells "$1" arms | train_cells "$1" "$seed"; done | python scripts/pool.py ;;
  text) for seed in $SEEDS; do for study in short_squad short_squad_d2 squad_paragraph; do
          cells $study arms | train_cells $study "$seed"; done; done | python scripts/pool.py ;;
  confirm)
    for seed in $SEEDS; do for study in $STUDIES; do cells "$study" core | train_cells "$study" "$seed"; done; done | python scripts/pool.py
    for seed in $SEEDS; do for study in $STUDIES; do cells "$study" core | score "$study" "$seed" test; done; done | python scripts/pool.py ;;
  test) for seed in $SEEDS; do for study in $STUDIES; do cells "$study" arms | score "$study" "$seed" test; done; done | python scripts/pool.py ;;
  costs) for seed in $SEEDS; do for study in $STUDIES; do cells "$study" arms | score "$study" "$seed" cost; done; done | bash -e ;;
  parts) for split in val test; do echo "python -m recall.parts --split $split --seeds $SEEDS"; done | python scripts/pool.py ;;
  removal)
    for seed in $SEEDS; do for study in series series_again; do cells $study arms | while read -r access arm; do
      [ -e "${RC_WORKSPACE:-workspace}/runs/recall/$study/$access/$arm/seed$seed/best.pt" ] && [ "$access" = state ] || continue
      for split in val test; do echo "python -m recall.removal --config configs/recall_$study.yaml --arm $arm --seed $seed --split $split"; done; done; done; done | python scripts/pool.py ;;
  report) python -m recall.analyze && python -m recall.analyze --split test --overview ;;
  *) sed -n '2,21p' "$0"; exit 1 ;;
esac
