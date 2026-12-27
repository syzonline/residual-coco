#!/usr/bin/env bash
# The step-decay study on GPT-2 small. Rerun the same command after an interruption: finished work is skipped.
#   GPUS=0 SEEDS="17" bash scripts/run_step_decay.sh pilot            # six arms, validation only
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_step_decay.sh confirm    # the same arms at every seed, then the test set
#   GPUS=0 SEEDS="17 29 43" bash scripts/run_step_decay.sh native2    # C and R trained with two slots in every stage
#   GPUS=0 SEEDS="17 29" bash scripts/run_step_decay.sh state         # C and R trained with older slots hidden
#   bash scripts/run_step_decay.sh report                             # tables and figures from saved rows, no training
# Four runs fit side by side on a 48 GB card and together train 1.6 times as fast as two: GPUS=0,0,0,0.
set -euo pipefail
source "$(dirname "$0")/common.sh"
MAIN=configs/gpt2_step_decay.yaml
NATIVE=configs/gpt2_step_decay_native2.yaml
STATE=configs/gpt2_state_only.yaml
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # keeps side-by-side runs close to their real peak

arms_of() { python -c "from config import load_config; print(*load_config('$1')['arms'])"; }

suites_of() {  # arm, split
  case $1 in
    direct|warmup) echo "core" ;;
    pause) echo "core horizon" ;;
    *) [ $2 = val ] && echo "core horizon controls per_slot step_cross" || echo "core horizon controls per_slot" ;;
  esac
}

train_study() {  # config: train every arm of every seed, one seed after the other, and score each on validation
  local config=$1 seed arm run after probes="trace fork readout"
  [ $config = $STATE ] || probes="$probes routes"   # there is no route to cut where older slots are never seen
  for seed in $SEEDS; do   # the shared warm-up of each seed, reused when it exists. It needs 19 GB, so one per GPU
    run="--config configs/gpt2_warmup.yaml --arm warmup --seed $seed"
    echo "python train.py $run && python evaluate.py $run --split val --suite core --missing"
  done | GPUS=$(echo "${GPUS:-}" | tr ',' '\n' | sort -u | paste -sd, -) python scripts/pool.py
  for seed in $SEEDS; do for arm in $(arms_of $config); do
    run="--config $config --arm $arm --seed $seed"
    case $arm in direct|pause) after= ;; *) after=" && python diagnostics.py $run --probe $probes --missing" ;; esac
    echo "python train.py $run && python evaluate.py $run --split val --suite $(suites_of $arm val) --missing$after"
  done; done | python scripts/pool.py
}

score_test() {  # config: only reached when every run above has finished and its epoch is chosen
  local config=$1 seed arm
  for seed in $SEEDS; do
    echo "python evaluate.py --config configs/gpt2_warmup.yaml --arm warmup --seed $seed --split test --suite core --missing"
    for arm in $(arms_of $config); do
      echo "python evaluate.py --config $config --arm $arm --seed $seed --split test --suite $(suites_of $arm test) --missing"
    done
  done | python scripts/pool.py
}

time_inference() {  # config, split: one job at a time on the first GPU, so that nothing else disturbs the clock
  local config=$1 split=$2 seed arm
  for seed in $SEEDS; do
    echo "python evaluate.py --config configs/gpt2_warmup.yaml --arm warmup --seed $seed --split $split --suite cost --missing"
    for arm in $(arms_of $config); do
      echo "python evaluate.py --config $config --arm $arm --seed $seed --split $split --suite cost --missing"
    done
  done | GPUS=${GPUS:+${GPUS%%,*}} env -u CUDA_MPS_PIPE_DIRECTORY python scripts/pool.py
}

case ${1:-} in
  pilot)
    SEEDS=${SEEDS:-17}
    train_study $MAIN; time_inference $MAIN val
    python analyze_step_decay.py --config $MAIN ;;
  confirm)
    SEEDS=${SEEDS:-$(seeds_of $MAIN)}
    train_study $MAIN; score_test $MAIN; time_inference $MAIN test
    python analyze_step_decay.py --config $MAIN ;;
  native2)
    SEEDS=${SEEDS:-$(seeds_of $NATIVE)}
    train_study $NATIVE; score_test $NATIVE; time_inference $NATIVE test
    python analyze_step_decay.py --config $NATIVE ;;
  state)
    SEEDS=${SEEDS:-$(seeds_of $STATE)}
    train_study $STATE; score_test $STATE; time_inference $STATE test
    python analyze_step_decay.py --config $STATE ;;
  report)
    for config in $MAIN $NATIVE $STATE; do python analyze_step_decay.py --config $config; done ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
