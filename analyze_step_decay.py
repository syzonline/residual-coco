"""Report of the step-decay study. Reads saved rows only, so it needs no GPU and no weights.

    python analyze_step_decay.py --config configs/gpt2_step_decay.yaml
    python analyze_step_decay.py --config configs/gpt2_step_decay_native2.yaml --split val
    python analyze_step_decay.py --config configs/gpt2_state_only.yaml

Writes results/<config>/<split>/: report.md, every table as CSV, predictions.jsonl.gz, horizons.png and, on validation,
late_slots.png. Once the three studies have their tables, it also draws results/root_cause.png. Runs that are not finished are
listed as pending and never enter a paired comparison.
"""

import argparse
import csv
import gzip
import json
from copy import copy

import numpy as np

from analyze import (BLUE, GRID, INK, MUTED, ORANGE, Runs, bootstrap, contrast, diagnostics, group, mean_em, read_json, table,
                     write_csv)
from config import RECORDS, RESULTS, ROOT, RUNS, arm_stages, load_config, read_rows, run_dir, trained_budget

C, R, FIRST, DECAY = STEP_ARMS = ("coconut", "residual", "residual_first", "residual_step_decay")
SHORT = {"warmup": "Explicit CoT", C: "C", R: "R", FIRST: "First", DECAY: "StepDecay", "pause": "Pause", "direct": "Direct"}
AQUA = "#00b894"
STYLE = {C: dict(color=BLUE, marker="o"), R: dict(color=ORANGE, marker="s"), FIRST: dict(color=AQUA, marker="^"),
         DECAY: dict(color=INK, marker="D"), "pause": dict(color=MUTED, marker="v", linestyle=(0, (4, 2)))}
SECONDARY = [(DECAY, R), (FIRST, C), (FIRST, R), (DECAY, FIRST), (R, C)]
STEPS = [("0-1", 0, 1), ("2", 2, 2), ("3", 3, 3), ("4+", 4, 99)]
MAIN, TWO_SLOTS, STATE_ONLY = "gpt2_step_decay", "gpt2_step_decay_native2", "gpt2_state_only"


def span(low, high, digits=1):
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def difference(runs, terms, keep=slice(None)):
    """EM and answer-NLL columns of one paired difference, or None if no seed has every cell."""
    em = contrast(runs, terms, keep=keep)
    if em is None:
        return None
    nll = contrast(runs, terms, "nll", keep)
    half = 4.30 * em["seed_sd"] / 3 ** 0.5 if em["seeds"] == 3 else None  # Student's t. Two seeds would say nothing about their spread
    return {"seeds": em["seeds"], "EM, pp": em["difference_pp"], "95% CI": span(em["ci_low"], em["ci_high"]), "per seed": em["per_seed"],
            "seed SD": em["seed_sd"], "95% CI over seeds": None if half is None else span(em["difference_pp"] - half, em["difference_pp"] + half),
            "only first right": em["wins"], "only second right": em["losses"],
            "answer NLL": nll["difference_pp"], "NLL 95% CI": span(nll["ci_low"], nll["ci_high"], 2)}


def signed(found):
    """The EM difference and its interval as one table cell."""
    return f"{found['EM, pp']:+.2f} {found['95% CI']}" if found else "pending"


# --------------------------------------------------------------------------------------------- what is finished


def status_rows(runs):
    """One cell per requested arm and seed. Nothing is hidden because it has not been run."""
    def cell(arm, seed):
        folder = run_dir(runs.cfg, arm, seed)
        if (arm, seed, "core") in runs.rows:
            return "done"
        if (folder / "selection.json").exists():
            return f"trained, not scored on {runs.split}"
        done = read_json(folder / "progress.json") or []
        return f"in training, {len(done)} of {len(arm_stages(runs.cfg, arm))} stages" if (folder / "run.json").exists() else "pending"

    return [{"arm": SHORT[arm]} | {f"seed {s}": cell(arm, s) for s in runs.cfg["seeds"]} for arm in ["warmup", *runs.cfg["arms"]]]


def main_rows(runs):
    out = []
    for arm in [*runs.cfg["arms"], "warmup"]:
        seeds = runs.seeds((arm, "core"))
        row = {"arm": SHORT[arm], "slots": trained_budget(runs.cfg, arm), "seeds": len(seeds)}
        if seeds:
            em = 100 * runs.values(arm, "core", seeds).mean(0)
            rows = [r for s in seeds for r in runs.rows[arm, s, "core"].values()]
            row |= {"EM %": float(em.mean()), "per seed": " / ".join(f"{e:.1f}" for e in em)}
            row["seed SD"] = float(em.std(ddof=1)) if len(seeds) > 1 else None
            row["answer NLL"] = None if rows[0]["nll"] is None else float(np.mean([r["nll"] for r in rows]))
            row |= {f"{k} %": 100 * sum(r["status"] == k for r in rows) / len(rows) for k in ("malformed", "truncated")}
            row["new tokens"] = float(np.mean([r["new_tokens"] for r in rows]))
        out.append(row)
    return out


def comparison_rows(runs):
    """The prespecified differences at the trained number of slots."""
    arms, primary = runs.cfg["arms"], tuple(runs.cfg["primary"])
    pairs = [("primary", *primary)] + [("secondary", a, b) for a, b in SECONDARY if (a, b) != primary]
    pairs += [("control", a, b) for b in ("pause", "direct") for a in STEP_ARMS] + [("control", "pause", "direct")]
    out = []
    for role, a, b in pairs:
        if a in arms and b in arms:
            found = difference(runs, [(1, a, "core"), (-1, b, "core")])
            out.append({"role": role, "difference": f"{SHORT[a]} − {SHORT[b]}"} | (found or {"seeds": 0, "95% CI": "pending"}))
    return out


# ---------------------------------------------------------------------------------------------- the later slots


def late_rows(runs, K):
    """G_late = EM_K − EM_2 and H_2 = EM_K − EM_K with x_2 repeated in slots 3..K, always next to their endpoints."""
    out = []
    for arm in runs.cfg["arms"]:
        gain = contrast(runs, [(1, arm, f"K{K}"), (-1, arm, "K2")]) if runs.seeds((arm, "K2")) else None
        held = contrast(runs, [(1, arm, "core"), (-1, arm, "hold_2")])
        if gain:
            out.append({"arm": SHORT[arm], "seeds": gain["seeds"], "EM at 2 slots": mean_em(runs, arm, "K2"), f"EM at {K} slots": mean_em(runs, arm, f"K{K}"),
                        "G_late, pp": gain["difference_pp"], "G_late 95% CI": span(gain["ci_low"], gain["ci_high"]), "G_late per seed": gain["per_seed"]}
                       | ({"EM with x2 held": mean_em(runs, arm, "hold_2"), "H_2, pp": held["difference_pp"],
                           "H_2 95% CI": span(held["ci_low"], held["ci_high"]), "H_2 per seed": held["per_seed"]} if held else {}))
    return out


def gap_rows(runs, K):
    """Two arms after the same number of slots, and how much more one of them gains from the slots that follow."""
    out = []
    for a, b in dict.fromkeys([tuple(runs.cfg["primary"]), *SECONDARY, (C, "pause"), (DECAY, "pause"), (R, "pause")]):
        if {a, b} <= set(runs.cfg["arms"]):
            terms = {f"at {k} slots": [(1, a, f"K{k}"), (-1, b, f"K{k}")] for k in (2, 4, K)}
            terms |= {f"gain after slot {k}": terms[f"at {K} slots"] + [(-w, arm, cond) for w, arm, cond in terms[f"at {k} slots"]] for k in (2, 4)}
            out.append({"difference": f"{SHORT[a]} − {SHORT[b]}"} | {label: signed(difference(runs, part)) for label, part in terms.items()})
    return out


def flow_rows(runs, K):
    """What happens to each answer between 2 and K slots. Counts are question-seed pairs."""
    out = []
    for arm in runs.cfg["arms"]:
        every = runs.seeds((arm, "K2"), (arm, f"K{K}"))
        for seeds in [[s] for s in every] + ([every] if len(every) > 1 else []):
            early, late = (runs.values(arm, cond, seeds).astype(bool) for cond in ("K2", f"K{K}"))
            fixed, lost = int((~early & late).sum()), int((early & ~late).sum())
            share = lambda part, whole: f"{part}/{whole} = {100 * part / whole:.1f}%" if whole else None
            out.append({"arm": SHORT[arm], "seed": seeds[0] if len(seeds) == 1 else "all", "both right": int((early & late).sum()),
                        "wrong → right": fixed, "right → wrong": lost, "both wrong": int((~early & ~late).sum()),
                        "corrected": share(fixed, int((~early).sum())), "reversed": share(lost, int(early.sum()))})
    return out


def shared_rows(runs, K):
    """The same flow on questions where two arms agree at 2 slots. Conditioning on model output, so descriptive only."""
    out = []
    for a, b in [(DECAY, C), *SECONDARY]:
        seeds = runs.seeds(*[(arm, cond) for arm in (a, b) for cond in ("K2", f"K{K}")]) if {a, b} <= set(runs.cfg["arms"]) else []
        if seeds:
            early = [runs.values(arm, "K2", seeds).astype(bool) for arm in (a, b)]
            late = [runs.values(arm, f"K{K}", seeds).astype(bool) for arm in (a, b)]
            wrong, right = ~early[0] & ~early[1], early[0] & early[1]
            out.append({"first / second": f"{SHORT[a]} / {SHORT[b]}", "seeds": len(seeds), "both wrong at 2": int(wrong.sum()),
                        "first corrects": int((wrong & late[0]).sum()), "second corrects": int((wrong & late[1]).sum()),
                        "both right at 2": int(right.sum()), "first keeps": int((right & late[0]).sum()), "second keeps": int((right & late[1]).sum())})
    return out


def horizon_rows(runs, K):
    label = {k: f"K={k}" + (" (extrapolated)" if k > K else "") for k in runs.cfg["horizons"]}
    return [{"arm": SHORT[arm]} | {label[k]: mean_em(runs, arm, f"K{k}") for k in label}
            for arm in runs.cfg["arms"] if runs.seeds((arm, "K0"))]


def replacement_rows(runs, K):
    """EM with slot inputs replaced at the trained budget. All other slots keep the inputs of the intact run."""
    names = {"core": "own", "replay": "x1 in all", "swap": "other question"} | {f"swap_{t}": f"other in {t}" for t in range(1, K + 1)}
    names |= {f"hold_{t}": f"x{t} held after {t}" for t in range(2, K)}
    matrix = [{"arm": SHORT[arm]} | {label: mean_em(runs, arm, cond) for cond, label in names.items()}
              for arm in STEP_ARMS if runs.seeds((arm, "swap"))]
    costs = []
    for arm in STEP_ARMS:
        for cond, label in list(names.items())[1:]:
            found = difference(runs, [(1, arm, "core"), (-1, arm, cond)])
            if found:
                costs.append({"arm": SHORT[arm], "condition": cond, "slots replaced": label} | found)
    return matrix, costs


def cross_rows(runs):
    """Fixed weights within a row. The diagonal is the matched rule."""
    return [{"trained as": SHORT[arm]} | {f"run as {SHORT[rule]}": mean_em(runs, arm, f"rule_{rule}") for rule in STEP_ARMS}
            for arm in STEP_ARMS if runs.seeds((arm, f"rule_{arm}"))]


# ------------------------------------------------------------------------------------------- inside the rollout


def question_interval(rows, value):
    """Mean over seeds per question, then the bootstrap over source questions."""
    by = group(rows, "id")
    means = np.array([np.mean([value(r) for r in by[key]]) for key in sorted(by)])
    clusters = np.unique([by[key][0]["source_id"] for key in sorted(by)], return_inverse=True)[1]
    return float(means.mean()), *bootstrap(means, clusters)


def fork_rows(cfg):
    """Effect of one changed coefficient when every later slot is computed anew. Also how exactly the native branch repeats."""
    out, gaps = [], []
    for arm in STEP_ARMS:
        rows = diagnostics(cfg, arm, "fork")
        native = {(r["seed"], r["id"], r["at"]): r for r in rows if r["branch"] == "native"}
        gaps += [(abs(r["nll"] - r["whole_nll"]), r["text"] != r["whole_text"]) for r in native.values()]
        for (at, branch), part in sorted(group(rows, "at", "branch").items()):
            base = native[part[0]["seed"], part[0]["id"], at]
            if branch == "native" or part[0]["alpha"] == base["alpha"]:
                continue
            same = lambda r: native[r["seed"], r["id"], at]
            nll = question_interval(part, lambda r: r["nll"] - same(r)["nll"])
            em = question_interval(part, lambda r: 100 * (r["correct"] - same(r)["correct"]))
            out.append({"weights": SHORT[arm], "transition": at, "native alpha": f"{base['alpha']:g}", "alpha used": f"{part[0]['alpha']:g}",
                        "seeds": len({r["seed"] for r in part}), "questions": len({r["id"] for r in part}),
                        "NLL change": nll[0], "NLL 95% CI": span(*nll[1:], 2), "EM change, pp": em[0], "EM 95% CI": span(*em[1:]),
                        "turn of next input, deg": float(np.median([r["next_read_turn_deg"] for r in part]))})
    check = {"largest NLL gap": max(g for g, _ in gaps), "answers that differ": sum(d for _, d in gaps), "rollouts": len(gaps)} if gaps else None
    return out, check


CUTS = {("own", "slots"): "attention from later slots to older slots", ("own", "answer"): "attention from the answer to all but the last slot",
        ("own", "both"): "both", ("none", "intact"): "the carry", ("none", "both"): "the carry and both"}


def route_rows(cfg):
    """What brings earlier results forward? EM lost at fixed weights when attention to older slots or the carry is removed."""
    short, full = [{"removed": "nothing (EM %)"}, *({"removed": label} for label in CUTS.values())], []
    for arm in STEP_ARMS:
        parts = group(diagnostics(cfg, arm, "routes"), "carry", "route")
        intact = {(r["seed"], r["id"]): r for r in parts.get(("own", "intact"), [])}
        if intact:
            short[0][SHORT[arm]] = f"{100 * np.mean([r['correct'] for r in intact.values()]):.1f}"
        for row, (cut, label) in zip(short[1:], CUTS.items()):
            if intact and (arm != C or cut[0] == "own"):  # C has no carry to remove
                change = {key: question_interval(parts[cut], lambda r: scale * (r[key] - intact[r["seed"], r["id"]][key]))
                          for key, scale in (("correct", 100), ("nll", 1))}
                row[SHORT[arm]] = f"{change['correct'][0]:+.1f} {span(*change['correct'][1:])}"
                full.append({"arm": SHORT[arm], "removed": label, "seeds": len({s for s, _ in intact}), "EM change, pp": change["correct"][0],
                             "EM 95% CI": span(*change["correct"][1:]), "NLL change": change["nll"][0], "NLL 95% CI": span(*change["nll"][1:], 2)})
    return short if full else [], full


def readout_rows(cfg, K, top=5):
    """How often the result of a written step is among the `top` most likely next tokens at one of the first slots, or at any slot."""
    rows = {arm: [r for r in diagnostics(cfg, arm, "readout") if r["rank"] and r["step"] <= 4] for arm in STEP_ARMS}
    base, out = {(r["seed"], r["id"], r["step"]): r for r in rows[C]}, []
    hit = lambda r, slots, key="rank": 100.0 * (min(r[key][:slots]) < top)
    for step, arm in ((step, arm) for step in range(1, 5) for arm in STEP_ARMS):
        part = [r for r in rows[arm] if r["step"] == step]
        if not part:
            continue
        row = {"result of step": step, "arm": SHORT[arm], "seeds": len({r["seed"] for r in part}), "questions": len({r["id"] for r in part})}
        row |= {f"by slot {k} %": float(np.mean([hit(r, k) for r in part])) for k in (2, K)}
        chance = [hit(r, K, "other") for r in part if r["other"]]
        row["by chance %"] = float(np.mean(chance)) if chance else None
        paired = [r for r in part if (r["seed"], r["id"], r["step"]) in base]
        for k in (2, K) if arm != C and paired else ():
            mean, low, high = question_interval(paired, lambda r: hit(r, k) - hit(base[r["seed"], r["id"], r["step"]], k))
            row[f"by slot {k}, against C"] = f"{mean:+.1f} {span(low, high)}"
        out.append(row)
    return out


METRICS = {"alpha": "alpha", "rms_s": "RMS s", "rms_b": "RMS b", "rms_delta": "RMS D", "r_b": "r, update / carry", "q_b": "q, its orthogonal part",
           "cos_b": "cos(D, b)", "read_turn_deg": "turn of input, deg"}


def mechanism_rows(cfg, K):
    """Medians and quartiles of every transition inside the trained budget, pooled over seeds and the fixed questions."""
    short, full = [], []
    for arm in STEP_ARMS:
        for (t,), rows in sorted(group(diagnostics(cfg, arm, "trace"), "t").items()):
            if 1 <= t < K and "r_b" in rows[0]:
                q = {m: np.percentile([r[m] for r in rows], [50, 25, 75]) for m in METRICS}
                key = {"arm": SHORT[arm], "transition": f"{t} → {t + 1}"}
                short.append(key | {METRICS[m]: float(v[0]) for m, v in q.items()} | {"alpha": f"{q['alpha'][0]:g}"})
                full.append(key | {"rows": len(rows)} | {f"{m}{tail}": float(x) for m, v in q.items() for tail, x in zip(("", "_q25", "_q75"), v)})
    return short, full


def stage_rows(cfg):
    """Validation loss of the text a stage keeps, right after that stage, and what replacing slots adds to it."""
    out = []
    for arm in cfg["arms"]:
        for number, stage in enumerate(arm_stages(cfg, arm), 1):
            files = [run_dir(cfg, arm, s) / f"stage{number}_slots.jsonl" for s in cfg["seeds"]]
            rows = [r for f in files if f.exists() for r in read_rows(f)]
            if rows:
                row = {"after stage": number, "arm": SHORT[arm], "slots": stage["latents"], "seeds": len({r["seed"] for r in rows}),
                       "loss, own slots": float(np.mean([r["own"] for r in rows]))}
                for name, label in (("hold_2", "x2 held adds"), ("swap_4", "other question in slot 4 adds")):
                    mean, low, high = question_interval(rows, lambda r: r[name] - r["own"])
                    row[label] = f"{mean:.3f} {span(low, high, 3)}"
                out.append(row)
    return sorted(out, key=lambda r: -r["after stage"])


def epoch_rows(cfg):
    """Validation loss after every epoch, and accuracy after those that hide every step. One value per seed."""
    out = []
    for arm in cfg["arms"]:
        done = [e for s in cfg["seeds"] for stage in read_json(run_dir(cfg, arm, s) / "progress.json") or [] for e in stage["epoch_results"]]
        row = {"arm": SHORT[arm]}
        for key, label, form in (("val_loss", "loss", "{:.3f}"), ("em", "EM %", "{:.1%}")):
            for (stage, epoch), rows in sorted(group([e for e in done if key in e], "stage", "epoch").items()):
                row[f"{label} {stage}.{epoch}"] = " / ".join(form.format(e[key]).rstrip("%") for e in rows)
        out.append(row)
    return out


def step_rows(runs, steps):
    """Exploratory: EM by the number of reference steps, with the primary difference and R − C."""
    out = []
    for label, low, high in STEPS:
        keep = (steps >= low) & (steps <= high)
        row = {"reference steps": label, "questions": int(keep.sum())}
        for arm in runs.cfg["arms"]:
            seeds = runs.seeds((arm, "core"))
            row[SHORT[arm]] = float(100 * runs.values(arm, "core", seeds)[keep].mean()) if seeds else None
        for a, b in dict.fromkeys([tuple(runs.cfg["primary"]), (R, C)]):
            row[f"{SHORT[a]} − {SHORT[b]}, pp"] = signed(difference(runs, [(1, a, "core"), (-1, b, "core")], keep))
        out.append(row)
    return out


def cost_rows(cfg, split):
    """One row per arm and GPU model, so that times from different hardware are never averaged."""
    out = []
    for arm in [*cfg["arms"], "warmup"]:
        by_gpu = {}
        for folder in (run_dir(cfg, arm, s) for s in cfg["seeds"]):
            run, stages = read_json(folder / "run.json"), read_json(folder / "progress.json") or []
            if run and len(stages) == len(arm_stages(cfg, arm)):
                setting = (run.get("gpu_slots") or "not recorded") + (" with MPS" if run.get("mps") else "")
                by_gpu.setdefault(run["device"], []).append((setting, stages, read_json(folder / "eval" / split / "cost.json")))
        for gpu, runs in sorted(by_gpu.items()):
            settings, progress, costs = zip(*runs)
            costs = [c for c in costs if c and c[0].get("device", gpu) == gpu]
            row = {"arm": SHORT[arm], "GPU": gpu, "runs": len(runs), "updates": sum(s["updates"] for s in progress[0])}
            row["training hours"] = float(np.mean([sum(s["train_seconds"] for s in p) for p in progress])) / 3600
            row |= {"GPUs setting": "; ".join(sorted(set(settings))), "peak GB": max(s["peak_memory_gb"] or 0.0 for p in progress for s in p)}
            row |= {f"ms per question, batch {c['batch_size']}": float(np.mean([r[i]["ms_per_example"] for r in costs])) for i, c in enumerate(costs[0])} if costs else {}
            out.append(row)
    return out


def archive_rows(runs):
    """The earlier C and R of seed 17 next to the same two runs of this study. Context only: they never enter a contrast.

    Data order and settings are the same, so the changed verdicts show what training a second time does on its own.
    """
    names = {"K2": "EM at 2 slots", "K4": "EM at 4 slots", "core": "EM at 6 slots", "hold_2": "EM with x2 held"}
    out, old = [], Runs(load_config(ROOT / "configs" / "gpt2_main.yaml"), runs.split)
    for arm in (C, R):
        if all((arm, 17, cond) in part.rows for part in (old, runs) for cond in names):
            for label, part in (("before this study", old), ("in this study", runs)):
                out.append({"arm": SHORT[arm], "trained": label}
                           | {name: 100 * float(part.values(arm, cond, [17]).mean()) for cond, name in names.items()})
            changed = old.values(arm, "core", [17]) != runs.values(arm, "core", [17])
            out[-1]["verdicts that changed at 6 slots"] = f"{int(changed.sum())} of {len(changed)}"
    return out


def against_main(runs, settings):
    """R − C of this study next to R − C of the main one at the same seeds. The last row is the change from the last setting to the first.

    settings = [(label, taken from the main study, condition), ...].
    """
    both, seeds = copy(runs), {"seeds": runs.seeds((C, "core"), (R, "core"))}
    main = Runs(load_config(ROOT / "configs" / f"{MAIN}.yaml") | seeds, runs.split)
    both.rows = runs.rows | {(f"{arm}, main", seed, cond): rows for (arm, seed, cond), rows in main.rows.items()}
    named = lambda found: {k.replace("EM, pp", "R − C, pp"): v for k, v in (found or {"95% CI": "pending"}).items()}
    out, cells = [], []
    for label, from_main, cond in settings:
        c, r = ((f"{arm}, main" if from_main else arm, cond) for arm in (C, R))
        cells.append((c, r))
        out.append({"models": label, "C": mean_em(both, *c), "R": mean_em(both, *r)} | named(difference(both, [(1, *r), (-1, *c)])))
    (c, r), (last_c, last_r) = cells[0], cells[-1]
    change = named(difference(both, [(1, *r), (-1, *c), (-1, *last_r), (1, *last_c)]))
    return out + [{"models": "first row minus last", "C": signed(difference(both, [(1, *c), (-1, *last_c)])),
                   "R": signed(difference(both, [(1, *r), (-1, *last_r)]))} | {k: v for k, v in change.items() if "right" not in k}]


# ------------------------------------------------------------------------------------------------------- output


def write_predictions(path, runs, steps, K):
    """Every scored answer with its rule, budgets and intervention. The generated text stays in the raw outputs."""
    fields = ("id", "source_id", "gold", "prediction", "status", "correct", "nll", "new_tokens")
    with gzip.open(path, "wt") as f:
        def write(arm, seed, rule, slots, intervention, row):
            facts = {"arm": arm, "seed": seed, "split": runs.split, "rule": rule, "trained_slots": trained_budget(runs.cfg, arm),
                     "evaluated_slots": slots, "intervention": intervention, "donor_id": row.get("donor_id"), "gold_steps": steps[row["id"]]}
            f.write(json.dumps(facts | {k: row[k] for k in fields}) + "\n")

        for (arm, seed, cond), rows in runs.rows.items():
            kind, _, value = cond.partition("_")
            for row in rows.values():
                write(arm, seed, value if kind == "rule" else arm, row["K"], cond if kind in ("swap", "hold", "replay") else None, row)
        if runs.split == "val":
            for arm in STEP_ARMS:
                for row in diagnostics(runs.cfg, arm, "fork"):
                    write(arm, row["seed"], arm, K, f"alpha_{row['at']}={row['alpha']:g}, later slots recomputed", row)


def new_axes(n, size, rows=1, **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "axes.titlesize": 9.5, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(rows, n // rows, figsize=size, constrained_layout=True, squeeze=False, **kwargs)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    return fig, axes.flatten()


LINE = dict(linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=0.8)


def horizon_figure(runs, K, path):
    """EM by number of slots before answering. Thin vertical lines span the seeds, slightly shifted per arm."""
    fig, (ax,) = new_axes(1, (7.6, 4.2))
    arms = [a for a in STYLE if a in runs.cfg["arms"]]
    for number, arm in enumerate(arms):
        points = [(k, 100 * runs.values(arm, f"K{k}", s).mean(0)) for k in runs.cfg["horizons"] if (s := runs.seeds((arm, f"K{k}")))]
        if points:
            x, y = [k + 0.09 * (number - (len(arms) - 1) / 2) for k, _ in points], [v.mean() for _, v in points]
            ax.vlines(x, [v.min() for _, v in points], [v.max() for _, v in points], color=STYLE[arm]["color"], linewidth=1.3, alpha=0.7)
            ax.plot(x, y, label=SHORT[arm], **STYLE[arm], **LINE)
    if "direct" in runs.cfg["arms"] and (seeds := runs.seeds(("direct", "core"))):
        level, right = 100 * runs.values("direct", "core", seeds).mean(), max(runs.cfg["horizons"])
        ax.plot([0, right], [level, level], color=MUTED, linewidth=1, linestyle=(0, (1, 2)), label="Direct (no slots)")
    ax.set_ylim(0, None)
    ax.axvspan(K, max(runs.cfg["horizons"]), color=GRID, alpha=0.35, lw=0)
    ax.annotate(f"beyond the {K} trained slots", (K, 0), xycoords=("data", "axes fraction"), xytext=(4, 5), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set(title=f"Exact match by slots used before answering, {runs.split} (%)", xlabel="latent slots", xticks=runs.cfg["horizons"])
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=6, frameon=False, fontsize=9)
    fig.savefig(path, dpi=180)


def late_figure(runs, K, path):
    """Do inputs that keep moving go with corrected answers? Between runs, then between questions of the same arm."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, axes = new_axes(3, (12.0, 3.7), sharey=True)
    for arm in STEP_ARMS:
        trace = group([r for r in diagnostics(runs.cfg, arm, "trace") if 2 <= r["t"] < K], "seed", "id")
        pairs, small = [], dict(markersize=7, markeredgecolor="white", markeredgewidth=0.8, linestyle="none")
        seeds = [s for s in runs.seeds((arm, "K2"), (arm, f"K{K}")) if any(key[0] == s for key in trace)]
        for number, seed in enumerate(seeds):
            early, late = runs.rows[arm, seed, "K2"], runs.rows[arm, seed, f"K{K}"]
            wrong = [i for i in early if not early[i]["correct"]]
            rate = 100 * np.mean([late[i]["correct"] for i in wrong])
            own = {key[1]: rows for key, rows in trace.items() if key[0] == seed}
            for ax, metric in zip(axes, ("read_turn_deg", "r_b")):
                x = float(np.median([np.mean([r[metric] for r in rows]) for rows in own.values()]))
                ax.plot(x, rate, label=SHORT[arm] if number == 0 else None, **{**STYLE[arm], **small})
            pairs += [(np.mean([r["read_turn_deg"] for r in own[i]]), late[i]["correct"]) for i in wrong if i in own]
        if len(pairs) >= 9:
            thirds = np.array_split(np.array(sorted(pairs), float), 3)
            axes[2].plot([t[:, 0].mean() for t in thirds], [100 * t[:, 1].mean() for t in thirds], label=SHORT[arm], **STYLE[arm], **LINE)
    axes[0].set(title="Between runs: turn of the input", xlabel=f"median over transitions 2 to {K - 1} (deg)",
                ylabel=f"wrong at 2 slots, right at {K} (%)")
    axes[1].set(title="Between runs: update relative to its carry", xlabel="median |D| / |b| (log)", xscale="log")
    axes[1].xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[2].set(title="Within an arm: thirds of the questions by turn", xlabel="mean turn of each third (deg)")
    axes[0].set_ylim(0, None)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=4, frameon=False, fontsize=9)
    fig.savefig(path, dpi=180)


CAUSE_TABLES = {"horizons": (MAIN, "test"), "mechanism": (MAIN, "val"), "replaced_slots": (MAIN, "test"), "comparisons": (MAIN, "test"),
                "two_slots": (TWO_SLOTS, "test"), "visibility": (STATE_ONLY, "test")}


def cause_figure(path):
    """The account given in results/SUMMARY.md, in four panels. Drawn from the tables of the three studies, so it needs no saved runs."""
    def rows(name, **where):
        with open(RESULTS.joinpath(*CAUSE_TABLES[name], f"{name}.csv")) as f:
            return [r for r in csv.DictReader(f) if where.items() <= r.items()]

    fig, axes = new_axes(4, (10.4, 7.2), rows=2)
    for number, (arm, name) in enumerate({C: "Coconut (C)", DECAY: "StepDecay", R: "Residual Coconut (R)"}.items()):
        def spans(ax, points):
            """(position, value, interval) with the arms side by side."""
            x, y, ends = zip(*((at + 0.16 * (number - 1), value, sorted(ends)) for at, value, ends in points))
            ax.vlines(x, *zip(*ends), color=STYLE[arm]["color"], linewidth=1.6, alpha=0.7)
            ax.plot(x, y, **STYLE[arm], **LINE | {"linewidth": 0})

        used, em = (0, 1, 2, 4, 6), rows("horizons", arm=SHORT[arm])[0]
        axes[0].plot(used, [float(em[f"K={k}"]) for k in used], label=name, **STYLE[arm], **LINE)
        axes[1].plot(range(2, 7), [float(r["read_turn_deg"]) for r in rows("mechanism", arm=SHORT[arm])], **STYLE[arm], **LINE)
        spans(axes[2], [(int(r["condition"][5:]), float(r["EM, pp"]), json.loads(r["95% CI"]))
                        for r in rows("replaced_slots", arm=SHORT[arm]) if r["condition"].startswith("swap_")])
        if arm != C:
            found = {1: rows("comparisons", difference=f"{SHORT[arm]} − C")[0]}
            if arm == R:
                found |= {0: rows("two_slots")[0], 2: rows("visibility")[0]}
            points = [(at, float(r.get("EM, pp") or r["R − C, pp"]), json.loads(r["95% CI"])) for at, r in sorted(found.items())]
            spans(axes[3], points)
            for at, value, _ in points:
                side = 1 if arm == R else -1
                axes[3].annotate(f"{value:+.1f}".replace("-", "−"), (at + 0.16 * (number - 1), value), xytext=(8 * side, 0),
                                 textcoords="offset points", ha="left" if side == 1 else "right", va="center", fontsize=8.5)
    axes[0].set(title="a  Exact match by slots used (test, %)", xlabel="slots used before answering", ylim=(0, None))
    axes[1].set(title="b  Turn of a slot's input against the slot before (validation, degrees)", xlabel="slot", xticks=range(2, 7), ylim=(0, None))
    axes[2].set(title="c  Points lost when one slot gets another question's input (test)", xlabel="slot")
    axes[3].set(title="d  Difference to Coconut by training setup (test, points)", xlim=(-0.5, 2.6), xticks=(0, 1, 2),
                xticklabels=("two slots", "six slots", "six slots,\nolder ones hidden"))
    axes[3].axhline(0, color=BLUE, linewidth=1.6)
    axes[3].annotate("Coconut", (-0.5, 0), xytext=(4, 4), textcoords="offset points", fontsize=8, color=MUTED)
    for ax, start in ((axes[0], 4), (axes[1], 4.5)):
        ax.axvspan(start, 6.3, color=GRID, alpha=0.45, lw=0)
        ax.annotate("slots 5 and 6", (start, 0), xytext=(4, 5), textcoords="offset points", fontsize=8, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False, fontsize=10)
    fig.savefig(path, dpi=180)


def write_report(cfg, split):
    runs, K, hidden = Runs(cfg, split), trained_budget(cfg, C), cfg["visible_slots"] == "newest"
    if not any(arm != "warmup" for arm, *_ in runs.rows):
        print(f"no {split} predictions under {RUNS / cfg['name']}")
        return
    out = RESULTS / cfg["name"] / split
    out.mkdir(parents=True, exist_ok=True)
    steps = {r["id"]: len(r["steps"]) for r in read_rows(RECORDS / cfg["dataset"] / f"{split}.jsonl")}
    sections = [f"# {cfg['name']} on {split}\n", f"{cfg['model']}, all {cfg['train_subset'] or 'training'} rows, {K} trained slots, seeds "
                f"{cfg['seeds']}, step_decay_gamma {cfg['step_decay_gamma']}, slots visible to later slots and the answer: {cfg['visible_slots']}. "
                "Generated by `analyze_step_decay.py` from saved rows.\n"]

    def add(name, title, rows, note="", full=None):
        if rows:
            columns = list(dict.fromkeys(k for r in rows for k in r))
            sections.extend([f"## {title}\n", *([note + "\n"] if note else []), table(rows, columns)])
            write_csv(out / f"{name}.csv", full or rows)

    chosen = " The same questions chose the epoch, so these values are slightly optimistic." if split == "val" else ""
    add("status", "What is finished", status_rows(runs), "Only seeds with every cell of a comparison enter it.")
    add("main", "Accuracy at the trained number of slots", main_rows(runs), "Greedy numeric exact match. Malformed and truncated answers count "
        "as wrong. Answer NLL is summed over the answer text of a question." + chosen)
    add("comparisons", "Paired differences", comparison_rows(runs), ("The first row is the primary endpoint of the study. " if split == "test" else
        "Validation only: the primary endpoint is the first row on the test set. ") + "Question means over the matched seeds, 10,000 resamples of "
        "source questions. The first interval is conditional on these trained models. The one over seeds covers the luck of a training run instead "
        "(Student's t on three per-seed differences). An interval that covers zero does not show equality.")
    if hidden:
        settings = [("only the newest slot is visible", False, "core"), ("every slot is visible", True, "core")]
        add("visibility", "Older slots hidden or visible", against_main(runs, settings), "Same seeds, rows, updates, GPU and precision. If the carry "
            "matters as a memory, R − C must be higher when it is the only one.")
    if K > 2:
        add("late_slots", "Do the later slots help?", late_rows(runs, K), f"G_late is EM at {K} slots minus EM at 2. H_2 is EM at {K} slots minus EM "
            f"when slots 3 to {K} repeat the input of slot 2. No model here was trained to stop at 2 slots, and stopping early moves the end marker.")
        add("gaps", "Differences between arms by slots used (EM, points)", gap_rows(runs, K), "Differences are paired. A large gain after slot 2 can also "
            "come from a poor answer at 2 slots, so read it next to that column.")
        add("flow", f"Answers that change between 2 and {K} slots", flow_rows(runs, K))
        add("shared", "The same, where two arms agree at 2 slots", shared_rows(runs, K), "Selected on model output, so descriptive only.")
    add("horizons", "Exact match by slots used (%)", horizon_rows(runs, K), f"Budgets above {K} are extrapolation.")
    matrix, costs = replacement_rows(runs, K)
    add("replaced_slots", "Exact match with slot inputs replaced (%)", matrix, "`other` is the input computed for another question. The paired "
        "cost of each replacement, with intervals, is in replaced_slots.csv." + (f" Older slots are hidden here, so replacing the input of slots 1 to {K - 1} "
        "must change nothing." if hidden else ""), costs)
    if split == "val":
        add("cross_rule", "Trained rule by inference rule (EM %)", cross_rows(runs), "Fixed weights within a row. A swapped rule is a distribution "
            "shift, so this does not show what training with a rule gains.")
        forks, check = fork_rows(cfg)
        add("forks", "One changed coefficient, later slots recomputed", forks, "Difference to the native coefficient at the same transition, on the "
            "fixed validation subset. Prompt, weights, earlier slots and slot count are shared." + (f" Check: over {check['rollouts']} rollouts the native "
            f"branch repeats the uninterrupted one with a largest NLL gap of {check['largest NLL gap']:.1e} and {check['answers that differ']} different answers." if check else ""))
        short, full = route_rows(cfg)
        add("routes", "What the answer depends on: attention to older slots, or the carry", short, "Change in EM on the fixed validation subset, in "
            "points. Fixed weights that were trained with every slot visible, so each cut is also a distribution shift. NLL is in routes.csv.", full)
        add("readout", "When the result of each step becomes readable", readout_rows(cfg, K), "Share of questions where the first token of the result is among "
            "the five most likely next tokens at some slot up to the named one. By chance is the same for the result of another question.")
        short, full = mechanism_rows(cfg, K)
        add("mechanism", "Scale and motion of each transition (medians)", short, "Effective carry b = (1 − alpha)(x + p) + alpha s, so that the next state "
            "is b + D. For C this includes the position embedding p, unlike `q` in the older reports. Quartiles are in mechanism.csv.", full)
        if not hidden:
            add("stage_slots", "Slot dependence during the curriculum (nats per question)", stage_rows(cfg),
                "Loss of the text that the stage still writes out.")
        add("epochs", "Validation after each epoch", epoch_rows(cfg), "One value per seed, the loss in nats per token. 4.2 is the second epoch of stage 4, "
            "which hides every step. In a stage with two slots R, First and StepDecay are the same function, so their spread there shows how much a "
            "second training run changes on its own.")
    add("reference_steps", "By number of reference steps (exploratory)", step_rows(runs, np.array([steps[i] for i in sorted(steps)])),
        "The number of written steps is not a measure of the reasoning a question needs.")
    if cfg["name"] == TWO_SLOTS:
        settings = [("trained with 2 slots", False, "core"), ("trained with 6 slots, stopped after 2", True, "K2"),
                    ("trained with 6 slots, all used", True, "core")]
        add("two_slots", "Two slots: trained that way, or a longer model stopped early", against_main(runs, settings), "Same seeds, rows and updates. The two-slot "
            "pairs were trained on a V100S in FP32, the others on a 4090 in BF16. Both models of a pair share a GPU, so compare R − C between the rows, not the accuracies.")
    add("cost", "Training and inference cost", cost_rows(cfg, split), "Training hours are wall time. `0,0,0,0` means that four runs shared the GPU, so "
        "compare hours only between equal settings and on the same GPU. Inference was timed with nothing else running.")
    if split == "val" and cfg["name"] == MAIN:
        add("archive", "Seed 17 trained twice, for context", archive_rows(runs), "The earlier pair is kept apart from this study. Data order and "
            "settings are the same, so the changed verdicts show what training a second time does on its own. The intervals above do not include that.")
    if any(runs.seeds((arm, "K0")) for arm in STEP_ARMS):
        horizon_figure(runs, K, out / "horizons.png")
        sections.append("![Exact match by slots used](horizons.png)\n")
    if split == "val" and K > 2 and any(diagnostics(cfg, arm, "trace") for arm in STEP_ARMS):
        late_figure(runs, K, out / "late_slots.png")
        sections.append("![Motion of the inputs and late corrections](late_slots.png)\n\nCorrections are measured on all validation questions, "
                        "motion on the traced subset.\n")
    write_predictions(out / "predictions.jsonl.gz", runs, steps, K)
    (out / "report.md").write_text("\n".join(sections))
    print(out / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", nargs="+", default=["val", "test"], choices=["val", "test"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    for split in args.split:
        write_report(cfg, split)
    if all(RESULTS.joinpath(*folder, f"{name}.csv").exists() for name, folder in CAUSE_TABLES.items()):
        cause_figure(RESULTS / "root_cause.png")


if __name__ == "__main__":
    main()
