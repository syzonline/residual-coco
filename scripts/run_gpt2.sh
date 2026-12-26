#!/usr/bin/env bash
# C against R on GPT-2 small. One seed, validation only.
# First a control for our training code: after one latent stage on the rows of run_stage1.sh, swapping in another
# question's slots must cost Coconut at least 1 nat per question. Otherwise stop, because C and R would tie for the same
# reason as on Qwen. The recipe is the published one for Coconut and was fixed before any GPT-2 run of ours.
#   bash scripts/run_gpt2.sh            # one 48 GB GPU, the pair side by side
set -euo pipefail
source "$(dirname "$0")/common.sh"
GPU=${GPU:-0}
run="--config configs/gpt2_warmup.yaml --arm warmup --seed 17"
echo "python train.py $run && python evaluate.py $run --split val --suite core" | GPUS=$GPU python scripts/pool.py

run="--config configs/gpt2_stage1.yaml --arm coconut --seed 17"
echo "python train.py $run && python evaluate.py $run --split val --suite core horizon controls && python diagnostics.py $run --probe slots" |
  GPUS=$GPU python scripts/pool.py
python scripts/slot_table.py configs/gpt2_stage1.yaml --gate 1

for arm in coconut residual; do
  run="--config configs/gpt2_main.yaml --arm $arm --seed 17"
  echo "python train.py $run && python evaluate.py $run --split val --suite core cross horizon controls per_slot && python diagnostics.py $run --probe trace slots"
done | GPUS=$GPU,$GPU python scripts/pool.py
for arm in coconut residual; do python scripts/slot_table.py configs/gpt2_main.yaml --arm $arm; done
python analyze.py --config configs/gpt2_main.yaml --split val
