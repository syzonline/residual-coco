#!/usr/bin/env bash
# Does a trained Coconut use its latent slots at all? One seed, validation only. Run this before comparing methods at a
# new data budget: if the slots are ignored, no carry rule can make a difference.
#   bash scripts/run_slot_check.sh configs/gsm_full.yaml
# Pass: trained-budget EM beats both K=0 and another question's slot inputs, each with a paired 95% interval above zero.
set -euo pipefail
source "$(dirname "$0")/common.sh"
CONFIG=${1:-configs/gsm_full.yaml}
SEEDS=${SEEDS:-17}
train_arms $CONFIG warmup
train_arms $CONFIG coconut
evaluate_arms $CONFIG val "core" warmup
evaluate_arms $CONFIG val "core horizon controls" coconut
python analyze.py --config $CONFIG --split val
python - $CONFIG <<'P'
import sys
from analyze import Runs, contrast
from config import load_config
runs = Runs(load_config(sys.argv[1]), "val")
low = []
for name, other in (("K=0", "K0"), ("other question's inputs", "swap"), ("replayed x1", "replay")):
    c = contrast(runs, [(1, "coconut", "core"), (-1, "coconut", other)])
    print(f"trained budget minus {name}: {c['difference_pp']:+.1f} pp [{c['ci_low']:.1f}, {c['ci_high']:.1f}]")
    low.append(c["ci_low"])
print("SLOT_CHECK", "PASS" if min(low[:2]) > 0 else "FAIL")
P
