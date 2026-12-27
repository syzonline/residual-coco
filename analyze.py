"""Turn saved predictions and diagnostics into tables, a figure and a compact prediction file.

    python analyze.py --config configs/gsm_main.yaml --split test

Writes results/<config>/<split>/: report.md, main.csv, contrasts.csv, flips_6_to_12.jsonl,
predictions.jsonl.gz and mechanism.png. Only finished runs are included. Nothing is imputed.
"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from functools import lru_cache

import numpy as np

from config import RESULTS, RUNS, load_config, read_rows, run_dir, trained_budget

ORDER = [
    "warmup", "direct", "pause", "coconut", "residual", "residual_first", "residual_step_decay", "agclr", "magnitude", "direction",
    "residual_stopgrad", "fixed_magnitude", "residual_first_short",
]
NAMES = {
    "warmup": "Explicit CoT (warm-up)", "direct": "No latent slots", "pause": "Pause as thought",
    "coconut": "C Coconut", "residual": "R Residual Coconut", "agclr": "AGCLR (adapted)",
    "residual_first": "First, R after slot 1 only", "residual_step_decay": "StepDecay, R fading by slot",
    "magnitude": "M restore magnitude", "direction": "D restore direction",
    "residual_stopgrad": "R, skip gradient stopped", "fixed_magnitude": "M, fixed schedule",
    "residual_first_short": "R, first carry shortened",
}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


class Runs:
    """Saved rows of one experiment and split, keyed by (arm, seed, condition) and then question id."""

    def __init__(self, cfg, split):
        self.cfg, self.split, self.rows = cfg, split, {}
        for arm in ORDER:
            for seed in cfg["seeds"]:
                for path in sorted((run_dir(cfg, arm, seed) / "eval" / split).glob("*.jsonl")):
                    self.rows[arm, seed, path.stem] = {r["id"]: r for r in read_rows(path)}

    def seeds(self, *cells):
        """Seeds for which every (arm, condition) cell exists, so that all contrasts stay paired."""
        return [s for s in self.cfg["seeds"] if all((arm, s, cond) in self.rows for arm, cond in cells)]

    def values(self, arm, cond, seeds, key="correct"):
        """(questions, seeds) matrix in a fixed question order."""
        ids = sorted(self.rows[arm, seeds[0], cond])
        return np.array([[float(self.rows[arm, s, cond][i][key]) for s in seeds] for i in ids])

    def clusters(self, arm, cond, seed):
        rows = self.rows[arm, seed, cond]
        return np.unique([rows[i]["source_id"] for i in sorted(rows)], return_inverse=True)[1]


@lru_cache(maxsize=8)
def resamples(groups, draws):
    """How often each source question is drawn. The same draws serve every quantity."""
    return np.random.default_rng(2026).multinomial(groups, np.full(groups, 1 / groups), size=draws)


def bootstrap(per_question, clusters, draws=10000):
    """95% interval of a mean, resampling source questions. Conditional on the fitted models."""
    groups = clusters.max() + 1
    totals, sizes = np.bincount(clusters, per_question, groups), np.bincount(clusters, minlength=groups)
    weights = resamples(groups, draws)
    return np.percentile(weights @ totals / (weights @ sizes), [2.5, 97.5])


def contrast(runs, terms, key="correct", keep=slice(None)):
    """Seed-averaged paired difference, in percentage points for `correct`. terms = [(weight, arm, condition), ...].

    `keep` restricts it to some questions, given as a mask over the sorted ids.
    """
    cells = [(arm, cond) for _, arm, cond in terms]
    seeds = runs.seeds(*cells)
    if not seeds:
        return None
    diff = (100 if key == "correct" else 1) * sum(w * runs.values(arm, cond, seeds, key) for w, arm, cond in terms)[keep]
    clusters = np.unique(runs.clusters(*cells[0], seeds[0])[keep], return_inverse=True)[1]
    low, high = bootstrap(diff.mean(1), clusters)
    per_seed = diff.mean(0)
    return {
        "seeds": len(seeds),
        "difference_pp": per_seed.mean(),
        "ci_low": low,
        "ci_high": high,
        "seed_sd": per_seed.std(ddof=1) if len(seeds) > 1 else None,
        "per_seed": " / ".join(f"{d:+.1f}" for d in per_seed),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def table(rows, columns):
    """Markdown table from dicts. None prints as a dash."""

    def cell(value):
        return "–" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(r.get(c)) for c in columns) + " |" for r in rows]) + "\n"


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def main_rows(runs):
    out = []
    for arm in ORDER:
        seeds = runs.seeds((arm, "core"))
        if not seeds:
            continue
        em = 100 * runs.values(arm, "core", seeds).mean(0)
        cells = [list(runs.rows[arm, s, "core"].values()) for s in seeds]
        flat = [r for rows in cells for r in rows]
        folders = [run_dir(runs.cfg, arm, s) for s in seeds]
        costs = [c for c in (read_json(f / "eval" / runs.split / "cost.json") for f in folders) if c]
        progress = [p for p in (read_json(f / "progress.json") for f in folders) if p]
        facts = read_json(folders[0] / "run.json") or {}
        row = {
            "arm": NAMES[arm],
            "seeds": len(seeds),
            "EM %": float(em.mean()),
            "seed SD": float(em.std(ddof=1)) if len(seeds) > 1 else None,
            "per seed": " / ".join(f"{e:.1f}" for e in em),
        }
        versus = contrast(runs, [(1, arm, "core"), (-1, "coconut", "core")]) if arm != "coconut" else None
        row["vs C (pp)"] = versus and versus["difference_pp"]
        row["95% CI"] = versus and f"[{versus['ci_low']:.1f}, {versus['ci_high']:.1f}]"
        row["wins/losses"] = versus and f"{versus['wins']}/{versus['losses']}"
        row |= {f"{k} %": 100 * sum(r["status"] == k for r in flat) / len(flat) for k in ("malformed", "truncated")}
        row["new tokens"] = sum(r["new_tokens"] for r in flat) / len(flat)
        for i, size in enumerate((1, 32)):
            row[f"ms/example (batch {size})"] = float(np.mean([c[i]["ms_per_example"] for c in costs])) if costs else None
        row["peak GB (batch 32)"] = costs[0][1]["peak_memory_gb"] if costs else None
        row["positions/example"] = costs[0][1]["processed_positions_per_example"] if costs else None
        hours = [sum(stage["train_seconds"] for stage in p) / 3600 for p in progress]
        row["train GPU-h"] = float(np.mean(hours)) if hours else None
        row["trainable params (M)"] = facts["trainable_parameters"] / 1e6 if facts else None
        out.append(row)
    return out


CONTRASTS = [
    ("R − C (primary)", [(1, "residual", "core"), (-1, "coconut", "core")]),
    ("R − M", [(1, "residual", "core"), (-1, "magnitude", "core")]),
    ("R − D", [(1, "residual", "core"), (-1, "direction", "core")]),
    ("R − M − D + C (interaction)",
     [(1, "residual", "core"), (-1, "magnitude", "core"), (-1, "direction", "core"), (1, "coconut", "core")]),
    ("R − R with skip gradient stopped (retrained)", [(1, "residual", "core"), (-1, "residual_stopgrad", "core")]),
    ("M − M with fixed schedule (retrained)", [(1, "magnitude", "core"), (-1, "fixed_magnitude", "core")]),
    ("R − AGCLR", [(1, "residual", "core"), (-1, "agclr", "core")]),
    ("C − pause", [(1, "coconut", "core"), (-1, "pause", "core")]),
    ("R − pause", [(1, "residual", "core"), (-1, "pause", "core")]),
    ("C weights: R rule − C rule", [(1, "coconut", "rule_residual"), (-1, "coconut", "rule_coconut")]),
    ("R weights: R rule − C rule", [(1, "residual", "rule_residual"), (-1, "residual", "rule_coconut")]),
    ("C weights: intact − replay x1", [(1, "coconut", "core"), (-1, "coconut", "replay")]),
    ("R weights: intact − replay x1", [(1, "residual", "core"), (-1, "residual", "replay")]),
    ("C weights: intact − other question's inputs", [(1, "coconut", "core"), (-1, "coconut", "swap")]),
    ("R weights: intact − other question's inputs", [(1, "residual", "core"), (-1, "residual", "swap")]),
    ("C weights: intact − no slots", [(1, "coconut", "core"), (-1, "coconut", "K0")]),
    ("R weights: intact − no slots", [(1, "residual", "core"), (-1, "residual", "K0")]),
    ("(R − C) in intact − no slots",
     [(1, "residual", "core"), (-1, "residual", "K0"), (-1, "coconut", "core"), (1, "coconut", "K0")]),
    ("(R − C) in intact − other question's inputs",
     [(1, "residual", "core"), (-1, "residual", "swap"), (-1, "coconut", "core"), (1, "coconut", "swap")]),
    ("C weights: intact − x2 repeated after slot 2", [(1, "coconut", "core"), (-1, "coconut", "hold_2")]),
    ("R weights: intact − x2 repeated after slot 2", [(1, "residual", "core"), (-1, "residual", "hold_2")]),
    ("(R − C) in intact − x2 repeated after slot 2",
     [(1, "residual", "core"), (-1, "residual", "hold_2"), (-1, "coconut", "core"), (1, "coconut", "hold_2")]),
    ("R weights: full R − first carry shortened",
     [(1, "residual", "rule_residual"), (-1, "residual", "rule_residual_first_short")]),
    ("M weights: per-example − fixed schedule",
     [(1, "magnitude", "rule_magnitude"), (-1, "magnitude", "rule_fixed_magnitude")]),
]


def mean_em(runs, arm, cond):
    seeds = runs.seeds((arm, cond))
    return float(100 * runs.values(arm, cond, seeds).mean()) if seeds else None


def per_slot_rows(runs):
    """EM when a single slot is replaced, and when the slots after t bring nothing new. The last column of the second
    kind is the intact run."""
    out, K = [], trained_budget(runs.cfg, "residual")
    for arm in ORDER:
        if runs.seeds((arm, "swap_1")):
            alone = {f"t={t}": mean_em(runs, arm, f"swap_{t}") for t in range(1, K + 1)}
            held = {f"t={t}": mean_em(runs, arm, {1: "replay", K: "core"}.get(t, f"hold_{t}")) for t in range(1, K + 1)}
            out += [{"arm": NAMES[arm], "slot inputs": "another question's in slot t only"} | alone,
                    {"arm": NAMES[arm], "slot inputs": "x_t repeated in every later slot"} | held]
    return out


def refine_rows(runs):
    """Wang et al. eq. 3 on Coconut weights, one row per seed and alpha present in this split."""
    out = []
    for (arm, seed, cond), rows in runs.rows.items():
        if cond.startswith("refine_"):
            em = [r["correct"] for r in rows.values()]
            base = runs.rows.get((arm, seed, "core"), {})
            out.append({"seed": seed, "alpha": cond.split("_")[1], "EM %": 100 * float(np.mean(em)),
                        "C EM %": 100 * float(np.mean([r["correct"] for r in base.values()])) if base else None})
    return out


def flips(runs, low="K6", high="K12"):
    """Questions whose correctness changes between two inference budgets of the same checkpoint."""
    out = []
    for arm in ("coconut", "residual"):
        for seed in runs.seeds((arm, low), (arm, high)):
            a, b = runs.rows[arm, seed, low], runs.rows[arm, seed, high]
            for i in sorted(a):
                if a[i]["correct"] != b[i]["correct"]:
                    kind = "correct_to_wrong" if a[i]["correct"] else "wrong_to_correct"
                    out.append({"arm": arm, "seed": seed, "id": i, "kind": kind, "gold": a[i]["gold"],
                                low: a[i]["text"], high: b[i]["text"]})
    return out


def diagnostics(cfg, arm, name):
    paths = [run_dir(cfg, arm, s) / "diagnostics" / f"{name}.jsonl" for s in cfg["seeds"]]
    return [row for p in paths if p.exists() for row in read_rows(p)]


def group(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def trace_rows(cfg):
    """Median and interquartile range per arm and slot, pooled over seeds and the fixed subset."""
    metrics = ["rms_s", "a", "cos_s_x", "delta_norm", "q", "read_turn_deg", "state_turn_deg", "epsilon_share", "nll"]
    out = []
    for arm in ORDER:
        for (t,), rows in sorted(group(diagnostics(cfg, arm, "trace"), "t").items()):
            entry = {"arm": arm, "t": t}
            for m in metrics:
                values = [r[m] for r in rows if m in r]
                if values:
                    entry[m], entry[f"{m}_q25"], entry[f"{m}_q75"] = map(float, np.percentile(values, [50, 25, 75]))
            out.append(entry)
    return out


def transition_rows(cfg):
    out = []
    for arm in ("coconut", "residual"):
        by = group(diagnostics(cfg, arm, "transition"), "branch")
        if not by:
            continue
        native = {(r["seed"], r["id"]): r for r in by["native",]}
        for branch in ("coconut", "magnitude", "direction", "residual"):
            rows = by[branch,]
            change = [r["nll"] - native[r["seed"], r["id"]]["nll"] for r in rows]
            em = [float(r["correct"]) - native[r["seed"], r["id"]]["correct"] for r in rows]
            out.append({"weights": NAMES[arm], "carry used once at t=3": NAMES[branch],
                        "median turn of x4 (deg)": float(np.median([r["next_read_turn_deg"] for r in rows])),
                        "median relative change of x4": float(np.median([r["next_read_change"] for r in rows])),
                        "mean change in answer NLL": float(np.mean(change)), "change in EM (pp)": 100 * float(np.mean(em))})
    return out


def gradient_rows(cfg):
    out = []
    for arm in ("coconut", "residual"):
        for (rule,), rows in group(diagnostics(cfg, arm, "gradient"), "rule").items():
            norms = np.median([r["grad_s"] for r in rows], axis=0)
            out.append({"weights": NAMES[arm], "backward pass": NAMES[rule]}
                       | {f"s{t + 1}": f"{g:.3g}" for t, g in enumerate(norms)})
    return out


def slot_rows(cfg):
    """Loss of the text after the slots with a run's own slots, what replacing them adds, and the paired R - C."""
    cost = {}
    for arm in ORDER:
        by = group(diagnostics(cfg, arm, "slots"), "id")
        if by:
            loss = {k: np.array([np.mean([r[k] for r in by[i]]) for i in sorted(by)]) for k in ("own", "none", "swap", "noise")}
            cost[NAMES[arm]] = {"own slots": loss["own"]} | {
                f"added by {label}": loss[k] - loss["own"]
                for k, label in (("none", "no slots"), ("swap", "another question's"), ("noise", "random inputs"))
            }
    c, r = (cost.get(NAMES[arm]) for arm in ("coconut", "residual"))
    if c and r:
        cost["R − C, paired"] = {k: r[k] - c[k] for k in c}

    def cell(values):
        low, high = bootstrap(values, np.arange(len(values)))
        return f"{values.mean():.2f} [{low:.2f}, {high:.2f}]"

    return [{"weights": name} | {k: cell(v) for k, v in row.items()} for name, row in cost.items()]


def figure(cfg, runs, traces, path):
    """State scale and relative update by slot, answer quality by inference budget, for C and R."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.titlesize": 10, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True)
    panels = [("rms_s", "Raw state scale, RMS(s)", "slot t"), ("q", "Relative orthogonal update, q", "slot t"),
              ("nll", "Answer NLL (nats)", "latent budget K"), ("em", "Exact match (%)", "latent budget K")]
    K = trained_budget(cfg, "residual")
    for ax, (metric, title, xlabel) in zip(axes, panels):
        for arm, color, marker in (("coconut", BLUE, "o"), ("residual", ORANGE, "s")):
            style = dict(color=color, marker=marker, markersize=5, linewidth=2, label=NAMES[arm])
            if metric == "em":
                points = [(k, runs.seeds((arm, f"K{k}"))) for k in cfg["horizons"]]
                points = [(k, 100 * runs.values(arm, f"K{k}", seeds).mean(0)) for k, seeds in points if seeds]
                if points:
                    x, y = [k for k, _ in points], [v.mean() for _, v in points]
                    ax.fill_between(x, [v.min() for _, v in points], [v.max() for _, v in points], color=color, alpha=0.15, lw=0)
                    ax.plot(x, y, **style)
            else:
                rows = [r for r in traces if r["arm"] == arm and metric in r]
                if rows:
                    x = [r["t"] for r in rows]
                    ax.fill_between(x, [r[f"{metric}_q25"] for r in rows], [r[f"{metric}_q75"] for r in rows], color=color, alpha=0.15, lw=0)
                    ax.plot(x, [r[metric] for r in rows], **style)
        ax.axvline(K, color=MUTED, linewidth=1, linestyle=(0, (2, 3)))
        ax.margins(y=0.15)  # room for the label
        ax.annotate("trained K", (K, 1), xycoords=("data", "axes fraction"), xytext=(3, -9), textcoords="offset points", fontsize=7, color=MUTED)
        ax.set(title=title, xlabel=xlabel, xticks=range(0, max(cfg["horizons"]) + 1, 2))
        if metric in ("rms_s", "q"):
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    if "primary" in cfg:  # its first contrast is not R - C
        raise SystemExit(f"{cfg['name']} has its own report: python analyze_step_decay.py --config {args.config}")
    runs = Runs(cfg, args.split)
    if not runs.rows:
        raise SystemExit(f"No {args.split} predictions under {RUNS / cfg['name']}. Run evaluate.py first.")
    out = RESULTS / cfg["name"] / args.split
    out.mkdir(parents=True, exist_ok=True)

    main_table = main_rows(runs)
    contrasts = [{"contrast": name, **c} for name, terms in CONTRASTS if (c := contrast(runs, terms))]
    traces, flipped = trace_rows(cfg), flips(runs)
    write_csv(out / "main.csv", main_table)
    write_csv(out / "contrasts.csv", contrasts)
    write_csv(out / "trace.csv", traces)
    if flipped:
        with open(out / "flips_6_to_12.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in flipped)
    with gzip.open(out / "predictions.jsonl.gz", "wt") as f:
        for rows in runs.rows.values():
            f.writelines(json.dumps(r) + "\n" for r in rows.values())

    rules = ("coconut", "residual", "magnitude", "direction")
    cross = [{"trained as": NAMES[arm]} | {f"run as {r}": mean_em(runs, arm, f"rule_{r}") for r in rules}
             for arm in ("coconut", "residual") if runs.seeds((arm, "rule_coconut"))]
    horizon = [{"arm": NAMES[arm]} | {f"K={k}": mean_em(runs, arm, f"K{k}") for k in cfg["horizons"]}
               for arm in ORDER if runs.seeds((arm, "K0"))]
    flip_counts = [{"arm": NAMES[a], "seed": s, "change from K=6 to K=12": kind, "questions": len(rows)}
                   for (a, s, kind), rows in sorted(group(flipped, "arm", "seed", "kind").items())]

    sections = [f"# {cfg['name']} on {args.split}\n", f"{cfg['model']}, {cfg['tuning']} tuning, dataset {cfg['dataset']}, "
                f"training rows {cfg['train_subset'] or 'all'}, seeds {cfg['seeds']}.\n"]

    def add(title, rows, note=""):
        if rows:
            sections.extend([f"## {title}\n", *([note + "\n"] if note else []), table(rows, list(dict.fromkeys(k for r in rows for k in r)))])

    interval = ("Intervals resample source questions 10,000 times with all seeds and methods kept together. They are "
                "conditional on the fitted models. Seed SD is shown separately.")
    add("Results", main_table, interval + " Train GPU-h excludes the shared warm-up, which has its own row.")
    add("Contrasts", contrasts, "Only the first row is the primary endpoint. All others are exploratory. Wins and "
        "losses count question-seed pairs. An interval that covers zero does not show equivalence.")
    add("Training rule by inference rule (EM %)", cross, "Fixed weights within a row. Does not isolate gradient effects.")
    add("Inference budget (EM %)", horizon, f"Trained at K={trained_budget(cfg, 'residual')}. Larger K is extrapolation, "
        "and any change in K also shifts the end marker.")
    add("What the slots are worth (nats per question, validation)", slot_rows(cfg), "Loss of the text that follows the "
        "slots in the last stage. A positive addition means that the run reads its own slots. Intervals resample questions.")
    add("Which slots the answer depends on (EM %)", per_slot_rows(runs), "All other slots keep the inputs of the intact run.")
    add("Flips between 6 and 12 slots", flip_counts)
    add("Residual embedding refinement at inference (Wang et al. eq. 3 only)", refine_rows(runs))
    add("One replaced transition (validation subset)", transition_rows(cfg))
    add("Median answer-NLL gradient norm at each raw state (validation subset)", gradient_rows(cfg),
        "A surrogate-gradient comparison at identical weights. It says nothing about training benefit by itself.")
    vjps = [r for arm in ("coconut", "residual") for r in diagnostics(cfg, arm, "vjp")]
    if vjps:
        worst = [max(r[k] for r in vjps) for k in ("skip_minus_stopped_error", "skip_minus_plain_error")]
        sections.append(f"Local VJP check with a unit upstream vector: the largest error of the identity term is {worst[0]:.2e}, "
                        f"and of I − P it is {worst[1]:.2e}.\n")
    if traces:
        figure(cfg, runs, traces, out / "mechanism.png")
        sections.append("## State scale, relative update and answer quality\n\n![mechanism](mechanism.png)\n\nLines are medians "
                        "with interquartile bands on the fixed validation subset. Exact match is the seed mean with the seed range, "
                        f"on {args.split}. Values are in trace.csv.\n")
    (out / "report.md").write_text("\n".join(sections))
    print(out / "report.md")


if __name__ == "__main__":
    main()
