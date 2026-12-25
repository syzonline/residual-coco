#!/usr/bin/env bash
# Conditional follow-ups. Choose them from the main results; each is a separate table.
#   bash scripts/run_followups.sh prosqa      # C, R and pause on ProsQA
#   bash scripts/run_followups.sh size        # C, R and CONTROL (default magnitude) on Qwen2.5-1.5B
#   bash scripts/run_followups.sh k12         # C and R trained with 12 slots; needs the gsm_main warm-ups
#   bash scripts/run_followups.sh full        # C and R on all augmented rows
#   bash scripts/run_followups.sh schedule    # retrained fixed schedule; needs run_main.sh's M arm
#   bash scripts/run_followups.sh first_norm  # retrained R with only the first carry shortened
#   bash scripts/run_followups.sh direct      # no-slot reference with the same curriculum
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONTROL=${CONTROL:-magnitude}
case ${1:-} in
  prosqa) CONFIG=configs/prosqa.yaml; ARMS="coconut residual pause" ;;
  size) CONFIG=configs/gsm_main_1p5b.yaml; ARMS="coconut residual $CONTROL" ;;
  k12) CONFIG=configs/gsm_k12.yaml; ARMS="coconut residual" ;;
  full) CONFIG=configs/gsm_full.yaml; ARMS="coconut residual" ;;
  schedule) CONFIG=configs/gsm_main.yaml; ARMS="fixed_magnitude" ;;
  first_norm) CONFIG=configs/gsm_main.yaml; ARMS="residual_first_short" ;;
  direct) CONFIG=configs/gsm_main.yaml; ARMS="direct" ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
SEEDS=${SEEDS:-$(seeds_of $CONFIG)}
train_arms $CONFIG warmup          # returns at once when the warm-up already exists
train_arms $CONFIG $ARMS
evaluate_arms $CONFIG test "core cost" warmup $ARMS
for arm in coconut residual; do
  case " $ARMS " in *" $arm "*)
    evaluate_arms $CONFIG test "cross horizon controls" $arm
    probe_arms $CONFIG "trace transition gradient" $arm ;;
  esac
done
python analyze.py --config $CONFIG --split test
