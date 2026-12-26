"""Do trained runs depend on their latent slots? Validation only, one block per config.

    python scripts/slot_table.py configs/stage1_base.yaml configs/stage1_both.yaml --arm coconut --need 10

Reads the suites core, horizon and controls and the probe slots. A run passes if its own slots beat no slots and another
question's slots by at least --need points of EM, with both paired 95% intervals above zero.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze import Runs, contrast
from config import load_config, read_rows, run_dir

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("configs", nargs="+")
parser.add_argument("--arm", default="coconut")
parser.add_argument("--need", type=float, default=10.0)
args = parser.parse_args()
for path in args.configs:
    cfg = load_config(path)
    runs = Runs(cfg, "val")
    seeds = runs.seeds((args.arm, "core"), (args.arm, "K0"), (args.arm, "swap"))
    if not seeds:
        print(f"{cfg['name']} {args.arm}: not finished")
        continue
    print(f"{cfg['name']} {args.arm}, seeds {seeds}: EM {100 * runs.values(args.arm, 'core', seeds).mean():.1f}%")
    margins = []
    for name, other in (("no slots", "K0"), ("another question's slots", "swap"), ("repeated first input", "replay")):
        c = contrast(runs, [(1, args.arm, "core"), (-1, args.arm, other)])
        em = 100 * runs.values(args.arm, other, seeds).mean()
        print(f"   {name:25s} {em:5.1f}%   own slots add {c['difference_pp']:+5.1f} pp [{c['ci_low']:.1f}, {c['ci_high']:.1f}]")
        margins.append(c["difference_pp"] if c["ci_low"] > 0 else 0.0)
    files = [run_dir(cfg, args.arm, s) / "diagnostics" / "slots.jsonl" for s in seeds]
    rows = [r for f in files if f.exists() for r in read_rows(f)]
    if rows:
        loss = {k: np.array([r[k] for r in rows]) for k in ("own", "swap", "noise", "none")}
        extra = ", ".join(
            f"{k} {(loss[k] - loss['own']).mean():+.2f} (se {(loss[k] - loss['own']).std(ddof=1) / len(rows) ** 0.5:.2f})"
            for k in ("swap", "noise", "none")
        )
        print(f"   loss of the kept text {loss['own'].mean():.2f} nats per question; replacing the slots adds: {extra}")
    print("   SLOT_CHECK", "PASS" if min(margins[:2]) >= args.need else "FAIL")
