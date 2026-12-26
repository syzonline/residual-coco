#!/usr/bin/env bash
# Does a trained Coconut use its latent slots at all? One seed, validation only. Run this before comparing methods at a
# new data budget: if the slots are ignored, no carry rule can make a difference.
#   bash scripts/run_slot_check.sh configs/gsm_full.yaml
# Pass: own slots beat no slots and another question's slots by at least NEED points (default 10), intervals above zero.
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONFIG=${1:-configs/gsm_full.yaml}
SEEDS=${SEEDS:-17}
train_arms $CONFIG warmup
train_arms $CONFIG coconut
evaluate_arms $CONFIG val "core" warmup
evaluate_arms $CONFIG val "core horizon controls" coconut
probe_arms $CONFIG "slots" coconut
python analyze.py --config $CONFIG --split val
python scripts/slot_table.py $CONFIG --need ${NEED:-10}
