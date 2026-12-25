#!/usr/bin/env bash
# Pilot: 4,096 rows, seed 17, validation only. The test split stays closed.
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONFIG=configs/gsm_pilot.yaml
SEEDS=${SEEDS:-$(seeds_of $CONFIG)}
train_arms $CONFIG warmup
train_arms $CONFIG coconut residual
evaluate_arms $CONFIG val "core cost" warmup
evaluate_arms $CONFIG val "core cross horizon controls refine cost" coconut residual
probe_arms $CONFIG "trace transition gradient" coconut residual
python analyze.py --config $CONFIG --split val
python scripts/estimate_runtime.py --pilot $CONFIG --target configs/gsm_main.yaml
