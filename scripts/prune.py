"""Delete one run's weights, but only after its outputs are complete. Nothing else is removed.

    python scripts/prune.py --config configs/gsm_main.yaml --arm pause --seed 17 --suite core horizon cost

Leaves pruned.json in the run folder, so train.py treats the run as finished and does not repeat it. Prune a warm-up
only after every arm that starts from it is trained.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import is_pruned, load_config, run_dir
from diagnostics import missing_probes
from evaluate import missing_suites

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--config", required=True)
parser.add_argument("--arm", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--split", default="test", choices=["val", "test"])
parser.add_argument("--suite", nargs="+", required=True, help="evaluation suites that must be complete")
parser.add_argument("--probe", nargs="*", default=[], help="diagnostics that must be complete")
args = parser.parse_args()
cfg = load_config(args.config)
folder = run_dir(cfg, args.arm, args.seed)
weights = folder / "best.pt"

missing = missing_suites(cfg, args.arm, args.seed, args.split, args.suite)
missing += missing_probes(cfg, args.arm, args.seed, args.probe)
if missing:
    sys.exit(f"kept {weights}: incomplete outputs {missing}")
if is_pruned(folder) and not weights.exists():
    print(f"{folder} was already pruned")
elif not weights.exists():
    sys.exit(f"{folder} has no finished weights")
else:
    size = weights.stat().st_size
    checked = {"split": args.split, "suites": args.suite, "probes": args.probe, "bytes": size}
    (folder / "pruned.json").write_text(json.dumps(checked, indent=2))
    weights.unlink()
    print(f"deleted {weights} ({size / 1e9:.1f} GB)")
