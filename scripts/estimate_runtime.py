"""Project training GPU-hours of a config from measured pilot throughput.

    python scripts/estimate_runtime.py --pilot configs/gsm_pilot.yaml --target configs/gsm_main.yaml

Scales seconds per example and epoch of the same curriculum stage. Assumes the same GPU, backbone, tuning mode and
micro-batch, and excludes evaluation. Arms missing from the pilot use the Residual Coconut rate.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RECORDS, arm_stages, load_config, run_dir

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pilot", required=True)
parser.add_argument("--target", required=True)
args = parser.parse_args()
pilot, target = load_config(args.pilot), load_config(args.target)


def rates(arm):
    """Seconds per example and epoch, keyed by (removed steps, slots)."""
    stages = json.loads((run_dir(pilot, arm, pilot["seeds"][0]) / "progress.json").read_text())
    return {(s["remove"], s["latents"]): s["train_seconds"] / (s["examples"] * s["epochs"]) for s in stages}


rows = target["train_subset"]
if rows is None:
    rows = json.loads((RECORDS / target["dataset"] / "summary.json").read_text())["splits"]["train"]["kept"]
total = 0.0
print(f"{target['name']}: {rows} rows, {len(target['seeds'])} seeds, single-GPU training hours")
for arm in ("warmup", "coconut", "residual", "pause", "agclr", "magnitude", "direction", "residual_stopgrad"):
    measured = rates(arm if arm in ("warmup", "coconut") else "residual")
    missing = {(s["remove"], s["latents"]) for s in arm_stages(target, arm)} - set(measured)
    if missing:
        sys.exit(f"the pilot has no timing for these (removed steps, slots) stages: {missing}")
    hours = sum(measured[s["remove"], s["latents"]] * rows * s["epochs"] for s in arm_stages(target, arm)) / 3600
    total += hours * len(target["seeds"])
    print(f"  {arm:18s} {hours:6.2f} h per seed   {hours * len(target['seeds']):7.2f} h for all seeds")
print(f"  {'total':18s} {'':17s}{total:9.2f} h")
