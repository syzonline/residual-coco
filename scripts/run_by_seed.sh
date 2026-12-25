#!/usr/bin/env bash
# One seed at a time. Weights are deleted once their outputs are complete, for disks that cannot hold every run.
#   bash scripts/run_by_seed.sh configs/gsm_main_1p5b.yaml "coconut residual magnitude" 17   # keeps C and R of seed 17
#   bash scripts/run_by_seed.sh configs/prosqa.yaml "coconut residual pause"                 # keeps no weights
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONFIG=$1 ARMS=$2 KEEP=${3:-}
for SEEDS in ${SEEDS:-$(seeds_of $CONFIG)}; do   # the helpers below read SEEDS
  train_arms $CONFIG warmup
  evaluate_arms $CONFIG test "core cost" warmup
  for arm in $ARMS; do
    suites="core cost" probes="" keep=
    case $arm in coconut|residual)
      suites="core cost cross horizon controls" probes="trace transition gradient"
      case " $KEEP " in *" $SEEDS "*) keep=1 ;; esac ;;
    esac
    train_arms $CONFIG $arm
    evaluate_arms $CONFIG test "$suites" $arm
    [ -z "$probes" ] || probe_arms $CONFIG "$probes" $arm
    [ -n "$keep" ] || prune_arms $CONFIG test "$suites" "$probes" $arm
  done
  prune_arms $CONFIG test "core cost" "" warmup   # every arm of this seed is trained
done
python analyze.py --config $CONFIG --split test
