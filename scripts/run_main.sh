#!/usr/bin/env bash
# Main comparison. The minimum useful study (C and R with all their interventions) finishes first.
#   bash scripts/run_main.sh                                    # configs/gsm_main.yaml
#   CONFIG=configs/gsm_original.yaml bash scripts/run_main.sh   # fallback data
#   STEP=core bash scripts/run_main.sh                          # only C and R
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONFIG=${CONFIG:-configs/gsm_main.yaml}
SEEDS=${SEEDS:-$(seeds_of $CONFIG)}
STEP=${STEP:-all}

train_arms $CONFIG warmup
train_arms $CONFIG coconut residual
evaluate_arms $CONFIG val "refine" coconut                     # picks alpha before the test split is read
evaluate_arms $CONFIG test "core cost" warmup
evaluate_arms $CONFIG test "core cross horizon controls refine cost" coconut residual
probe_arms $CONFIG "trace transition gradient" coconut residual
python analyze.py --config $CONFIG --split test
[ "$STEP" = core ] && exit 0

train_arms $CONFIG pause agclr magnitude direction residual_stopgrad
evaluate_arms $CONFIG test "core horizon cost" pause agclr magnitude direction residual_stopgrad
probe_arms $CONFIG "trace" magnitude direction
probe_arms $CONFIG "schedule" magnitude
evaluate_arms $CONFIG test "cross" magnitude                   # fixed schedule on the same M checkpoint
python analyze.py --config $CONFIG --split test

if [ -n "${PRUNE:-}" ]; then   # keeps the warm-ups, C and R
  prune_arms $CONFIG test "core horizon cost" "" pause agclr residual_stopgrad
  prune_arms $CONFIG test "core horizon cost" "trace" direction
  prune_arms $CONFIG test "core horizon cost cross" "trace schedule" magnitude
fi
