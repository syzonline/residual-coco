#!/usr/bin/env bash
# The online study: one vector follows a dialogue or a series of edits, written once per user turn. GPT-2 small, one GPU is enough.
# Rerun the same command after an interruption: finished work is skipped.
#   bash scripts/run_online.sh prepare                              # both releases at pinned commits, their records, the new Series documents
#   GPUS=0 SEEDS="17" bash scripts/run_online.sh train              # every arm on both dialogue sets and the Series baselines, validation only
#   EPOCHS=6 GPUS=0 SEEDS="17 29 43" bash scripts/run_online.sh references   # two models without a rule: the last exchange only, the whole dialogue read again
#   bash scripts/run_online.sh check                                # alignment, leakage, writes, scorers, selection, blends, paired events
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_online.sh test         # the test sets, once the epoch of every run is chosen
#   bash scripts/run_online.sh report                               # tables from saved predictions, no GPU
# EPOCHS=6 in front of train, check, test and report does the same for the longer training, where Coconut and Residual Coconut of the Series run as well.
# Coconut and Residual Coconut of the Series with three epochs, and the warm-up of every Series run, come from the earlier study:
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_recall.sh start
#   GPUS=0 SEEDS="17 29 43" STUDIES=series bash scripts/run_recall.sh confirm
# Three runs fit side by side on a card with 48 GB: GPUS=0,0,0. STUDIES="sgd" limits train to some studies.
set -euo pipefail
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MULTIWOZ=https://raw.githubusercontent.com/smartyfh/MultiWOZ2.4/6807c1d85f547fcaae10494d26991d2d37c90a63/data/MULTIWOZ2.4.zip
SGD=https://codeload.github.com/google-research-datasets/dstc8-schema-guided-dialogue/tar.gz/e852981ae34990f4358979625854259302feaa78

found() { python -c "from config import find_asset; raise SystemExit(find_asset('datasets', '$1') is None)"; }

pinned() {  # dataset folder, one file in it, all files that are read, SHA-256 of these in this order
  local folder
  folder=$(python -c "from config import find_asset; print(str(find_asset('datasets', '$1/$2')).removesuffix('/$2'))")
  [ "$(cd "$folder" && export LC_ALL=C && cat $3 | sha256sum | cut -d' ' -f1)" = "$4" ] || { echo "$folder is not the pinned release"; exit 1; }
}

online() {  # "study access arm" of every run of the comparison, with the two reused ones or the references
  local study
  for study in $ALL; do cells $study arms | sed "s/^/$study /"; done
  if [ $EPOCHS = 3 ]; then printf 'series state %s\n' coconut residual
  else for study in $REFERRED; do cells $study references | sed "s/^/$study /"; done; fi
}

SEEDS=${SEEDS:-17}
EPOCHS=${EPOCHS:-3}
case $EPOCHS in
  3) ALL="multiwoz24 sgd series_online" ;;
  6) ALL="multiwoz24_6ep sgd_6ep series_6ep" ;;
  *) echo "EPOCHS is 3 or 6"; exit 1 ;;
esac
STUDIES=${STUDIES:-$ALL}
REFERRED="sgd_6ep multiwoz24_6ep"   # the studies that have references
runs=${RC_WORKSPACE:-workspace}/runs/recall
case ${1:-} in
  prepare)
    data=workspace/datasets
    if ! found multiwoz24/data.json; then
      fetch multiwoz24.zip "$MULTIWOZ"
      unzip -qjo $data/multiwoz24.zip '*/data.json' '*ListFile.json' '*/ontology.json' '*/README.json' -d $data/multiwoz24 && rm $data/multiwoz24.zip
    fi
    if ! found sgd/train/schema.json; then
      fetch sgd.tar.gz "$SGD"
      mkdir -p $data/sgd && tar xzf $data/sgd.tar.gz --strip-components 1 -C $data/sgd && rm $data/sgd.tar.gz
    fi
    pinned multiwoz24 data.json "data.json valListFile.json testListFile.json" 05f2cc991e226368b85247677122cbf1ff96d6f37ddb483a2b2251b2a363cb8f
    pinned sgd train/schema.json "train/*.json dev/*.json test/*.json" 4688dedcc1d9c18b034ef1de8d1ce9fa2435cb947bd6b19d1e52d598960f7eb1
    python -m recall.dialogue multiwoz24 & first=$!
    python -m recall.dialogue sgd & wait $first; wait $!
    [ -e "${RC_WORKSPACE:-workspace}/records/recall/series/test.jsonl" ] || python -m recall.data
    python -m recall.data fresh ;;
  train) for seed in $SEEDS; do for study in $STUDIES; do cells "$study" arms | train_cells "$study" "$seed"; done; done | python scripts/pool.py ;;
  references) for seed in $SEEDS; do for study in $REFERRED; do cells "$study" references | train_cells "$study" "$seed"; done; done | python scripts/pool.py ;;
  check) for seed in $SEEDS; do python scripts/check_online.py --seed $seed --epochs $EPOCHS; done ;;
  test)
    unfinished=$(for seed in $SEEDS; do online | while read -r study access arm; do
      [ -e "$runs/$study/$access/$arm/seed$seed/selection.json" ] || echo "$study $access $arm seed $seed"; done; done)
    [ -z "$unfinished" ] || { printf 'Every epoch has to be chosen before the first test score. Not finished:\n%s\n' "$unfinished"; exit 1; }
    for seed in $SEEDS; do online | while read -r study access arm; do
      case $study in series*) split=fresh ;; *) split=test ;; esac
      echo "$access $arm" | score "$study" "$seed" $split; done; done | python scripts/pool.py ;;
  report) python -m recall.online_report --epochs $EPOCHS ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
