#!/usr/bin/env bash
# Which training change makes Coconut use its latent slots? Slot input size x learning rate, one latent stage, seed 17,
# validation only. Needs the gsm_full warm-up.
# Rule, fixed before the first run: take the cell where swapping in another question's slots costs the most loss, if it
# costs at least 1 nat per question and EM is no more than 2 points below stage1_base. With no such cell, no recipe is
# chosen. For scale: swapping costs the published GPT-2 Coconut about 3 nats after its first latent stage.
#   GPUS=0,0 bash scripts/run_stage1.sh     # two cells at a time on one 48 GB card
set -euo pipefail
source "$(dirname "$0")/common.sh"
CELLS=${CELLS:-stage1_both stage1_base stage1_lr stage1_size}
for cell in $CELLS; do
  run="--config configs/$cell.yaml --arm coconut --seed 17"
  echo "python train.py $run && python evaluate.py $run --split val --suite core horizon controls && python diagnostics.py $run --probe slots"
done | python scripts/pool.py
python scripts/slot_table.py $(printf 'configs/%s.yaml ' $CELLS)
