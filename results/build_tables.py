"""Build the tables and figures that SUMMARY.md uses. Reads saved outputs only, so it needs no GPU and no weights.

    python results/build_tables.py

Needs numpy, matplotlib, pyyaml and the raw outputs of the runs. If workspace/runs is empty, unpack them first:
    tar xzf results/raw_outputs.tar.gz -C workspace
"""

import gzip
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import BLUE, CONTRASTS, GRID, INK, MUTED, NAMES, ORANGE, ORDER, Runs, diagnostics, group, read_json, write_csv
from config import RECORDS, ROOT, RUNS, load_config, read_rows, run_dir, trained_budget

STUDIES = {  # config name -> split its results are reported on
    "gsm_pilot": "val", "gsm_main": "test", "stage1_base": "val", "stage1_size": "val", "stage1_lr": "val",
    "stage1_both": "val", "gpt2_stage1": "val", "gpt2_main": "val",
}
SLOT_TESTS = {  # weights -> per-question outcome of replacing slots one by one, from a separate probe
    "gpt2_main after stage 3": "gpt2_main/val/slot_tests_stage3.json.gz",
    "gpt2_main": "gpt2_main/val/slot_tests_final.json.gz",
    "gpt2_published": "gpt2_published/val/slot_tests.json.gz",
}
WIDTH = {"Qwen2.5-0.5B": 896, "gpt2": 768}  # hidden size
STEPS = [("0-1", 0, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5+", 5, 99), ("all", 0, 99)]
SHORT = {"warmup": "CoT", "coconut": "C", "residual": "R", "pause": "pause", "agclr": "AGCLR", "magnitude": "M",
         "direction": "D", "residual_stopgrad": "R_stopgrad"}


@lru_cache(None)
def resamples(n, draws=10000):
    """Question weights of each bootstrap draw, the same draws as analyze.py. No question repeats in val or test."""
    return np.random.default_rng(2026).multinomial(n, np.full(n, 1 / n), size=draws) / n


def interval(values):
    return np.percentile(resamples(len(values)) @ values, [2.5, 97.5])


def paired(diff):
    """Mean of a (questions, seeds) matrix of paired differences in correctness, in percentage points."""
    diff = 100 * diff
    (low, high), per_seed = interval(diff.mean(1)), diff.mean(0)
    return {
        "questions": len(diff), "seeds": len(per_seed), "difference_pp": per_seed.mean(), "ci_low": low, "ci_high": high,
        "seed_sd": per_seed.std(ddof=1) if len(per_seed) > 1 else None, "per_seed": " / ".join(f"{d:+.1f}" for d in per_seed),
        "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
    }


def meaning(arm, cond):
    """What a condition does to the slots, in words."""
    if arm == "warmup":
        return "explicit reasoning, no slots"
    fixed = {"core": "own slots (the normal run)", "K0": "no slots", "replay": "x_1 repeated in every slot",
             "swap": "another question's inputs in every slot"}
    if cond in fixed:
        return fixed[cond]
    kind, _, value = cond.partition("_")
    return {
        "swap": f"another question's input in slot {value} only", "hold": f"x_{value} repeated in every slot after {value}",
        "rule": f"same weights, run with the {value} rule", "refine": f"same weights, Wang et al. eq. 3 with alpha {value}",
        "after": f"own inputs up to slot {value}, another question's after it",
        "only": f"own input in slot {value} only, another question's elsewhere",
    }.get(kind, f"answer after slot {cond[1:]}")


# ---------------------------------------------------------------------------------------------- one row per run


def setting_rows():
    """Resolved settings, one column per folder under workspace/runs."""
    columns = {}
    for folder in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        files = sorted(folder.glob("*/seed*/run.json"))
        arms = [arm for arm in ORDER if (folder / arm).exists()]
        facts = read_json(next(f for f in files if f.parts[-3] in ("coconut", "warmup")))  # AGCLR adds 2.4M gate weights
        cfg = {"lr_decay": "cosine", "slot_input": "norm"} | facts["config"]  # the first runs predate these two options
        stages = [f"hide {s['remove']} step(s), {s['latents']} slots, {s['epochs']} epoch(s)" for s in cfg["stages"]]
        columns[folder.name] = {
            "model": cfg["model"], "tuning": cfg["tuning"], "trainable parameters": facts["trainable_parameters"],
            "arms": ", ".join(arms), "seeds": ", ".join(sorted({f.parts[-2][4:] for f in files})),
            "dataset": cfg["dataset"], "training rows": cfg["train_subset"] or 385620,
            "warm-up": f"{cfg['warmup_epochs']} epochs of explicit reasoning, from {cfg.get('warmup_from') or folder.name}",
            "latent stages": "none, warm-up only" if arms == ["warmup"] else "; ".join(stages),
            "optimizer": "AdamW, reset at every stage", "batch size": cfg["batch_size"], "micro-batch": cfg["micro_batch"],
            "peak learning rate": cfg["lr"][cfg["tuning"]], "learning rate after its warm-up": {"none": "constant"}.get(cfg["lr_decay"], "cosine to 0 within each stage"),
            "learning-rate warm-up": f"{cfg['warmup_frac']:.0%} of each stage", "weight decay": cfg["weight_decay"],
            "gradient clipping": cfg["grad_clip"], "slot input": {"norm": "N(s) as is", "token": "N(s) rescaled to token size"}[cfg["slot_input"]],
            "precision": f"FP32 weights, {cfg['precision']} autocast", "new tokens allowed": cfg["max_new_tokens"]["cot" if arms == ["warmup"] else "answer"],
            "hardware": facts["device"], "software": ", ".join(f"{k} {v}" for k, v in facts["versions"].items()),
        }
    names = list(next(iter(columns.values())))
    return [{"setting": name} | {study: values[name] for study, values in columns.items()} for name in names]


def run_rows():
    """One row per trained model, and one per validation pass during its training."""
    runs, passes, log, use = [], [], [], []
    for path in sorted(RUNS.glob("*/*/seed*/run.json")):
        folder, facts, progress = path.parent, read_json(path), read_json(path.parent / "progress.json")
        who = {"study": folder.parts[-3], "arm": folder.parts[-2], "seed": int(folder.name[4:])}
        chosen = read_json(folder / "selection.json") or {}
        runs.append(who | {
            "updates": sum(s["updates"] for s in progress), "examples_seen": sum(s["examples"] * s["epochs"] for s in progress),
            "train_hours": sum(s["train_seconds"] for s in progress) / 3600, "peak_memory_gb": max(s["peak_memory_gb"] for s in progress),
            "trainable_parameters": facts["trainable_parameters"], "selected_epoch_of_last_stage": chosen.get("epoch"),
            "val_em_pct": 100 * chosen["em"] if chosen else None, "val_answer_nll": chosen.get("nll"),
            "weights_kept_on_server": not (folder / "pruned.json").exists(),
        })
        for number, stage in enumerate(progress, 1):
            for result in stage["epoch_results"]:
                passes.append(who | {"stage": number, "epoch": result["epoch"], "steps_hidden": stage["remove"], "slots": stage["latents"],
                                     "val_loss_per_token": result["val_loss"], "val_em_pct": 100 * result["em"] if "em" in result else None,
                                     "val_answer_nll": result.get("nll")})
        starts = np.cumsum([0] + [s["updates"] for s in progress])
        for row in read_rows(folder / "log.jsonl"):
            if "loss" in row:
                log.append(who | {k: row[k] for k in ("stage", "epoch", "update", "of", "loss", "grad_norm", "seconds")})
            elif "slot_use" in row:
                own, examples = row["slot_use"]["own"], int(starts[row["stage"] - 1] + row["update"]) * facts["config"]["batch_size"]
                use.append(who | {"stage": row["stage"], "update": row["update"], "examples_seen": examples, "own_loss": own}
                           | {f"added_by_{k}": row["slot_use"][k] - own for k in ("swap", "noise", "none")})
    return runs, passes, log, use


# --------------------------------------------------------------------------------------- accuracy and contrasts


def accuracy_rows(runs, split, seen):
    """One row per run and condition. A warm-up shared by several studies appears once, under its own folder."""
    out = []
    for (arm, seed, cond), rows in runs.rows.items():
        study = run_dir(runs.cfg, arm, seed).parts[-3]
        if (study, arm, seed, split, cond) in seen:
            continue
        seen.add((study, arm, seed, split, cond))
        flat, own = list(rows.values()), runs.rows.get((arm, seed, "core"))
        n, em = len(flat), np.mean([r["correct"] for r in flat])
        row = {"study": study, "split": split, "arm": arm, "seed": seed, "condition": cond, "meaning": meaning(arm, cond),
               "slots": flat[0]["K"], "questions": n, "em_pct": 100 * em, "standard_error": 100 * (em * (1 - em) / n) ** 0.5,
               "answer_nll": None if flat[0]["nll"] is None else np.mean([r["nll"] for r in flat])}
        if own and cond != "core":
            row["answers_changed_pct"] = 100 * np.mean([r["prediction"] != own[r["id"]]["prediction"] for r in flat])
        if own and "donor_id" in flat[0]:
            donor = [own[r["donor_id"]]["prediction"] for r in flat]
            row["gives_donors_answer_pct"] = 100 * np.mean([r["prediction"] == d is not None for r, d in zip(flat, donor)])
        row |= {f"{k}_pct": 100 * np.mean([r["status"] == k for r in flat]) for k in ("malformed", "truncated")}
        out.append(row | {"new_tokens": np.mean([r["new_tokens"] for r in flat])})
    return out


def contrast_rows(study, runs, split, steps):
    """Paired differences. Only R - C at the trained number of slots is the primary endpoint."""
    out, cfg = [], runs.cfg

    def add(kind, name, *terms, keep=slice(None)):
        seeds = runs.seeds(*[(arm, cond) for _, arm, cond in terms])
        if seeds:
            diff = sum(w * runs.values(arm, cond, seeds) for w, arm, cond in terms)
            out.append({"study": study, "split": split, "kind": kind, "contrast": name} | paired(diff[keep]))

    for i, (name, terms) in enumerate(CONTRASTS):
        add("in report.md" if i else "primary", name, *terms)
    C, R = "coconut", "residual"
    for arm in ORDER:
        if arm not in (C, R):  # report.md has these for C and R
            add("other arms", f"{NAMES[arm]} − C", (1, arm, "core"), (-1, C, "core"))
            add("other arms", f"{NAMES[arm]}: intact − no slots", (1, arm, "core"), (-1, arm, "K0"))
    for k in cfg["horizons"]:
        add("by slots used", f"R − C with {k} slots", (1, R, f"K{k}"), (-1, C, f"K{k}"))
    for label, low, high in STEPS:
        keep, text = (steps >= low) & (steps <= high), "all questions" if label == "all" else f"{label}-step questions"
        if label != "all":
            add("by gold steps", f"R − C, {text}", (1, R, "core"), (-1, C, "core"), keep=keep)
        for arm in (C, R):
            add("gain from slots 3-6", f"{SHORT[arm]}: 6 slots − 2 slots, {text}", (1, arm, "K6"), (-1, arm, "K2"), keep=keep)
        add("gain from slots 3-6", f"(R − C) in 6 slots − 2 slots, {text}", (1, R, "K6"), (-1, R, "K2"), (-1, C, "K6"), (1, C, "K2"), keep=keep)
        if label != "all":
            add("by gold steps", f"R − C with 2 slots, {text}", (1, R, "K2"), (-1, C, "K2"), keep=keep)
    return out


def epoch_rows(study, cfg):
    """R - C on validation after each epoch of the last stage, and what the last epoch added to each arm. It was selected in every run."""
    out, last = [], {}
    for epoch in range(1, cfg["stages"][-1]["epochs"] + 1):
        files = {arm: [run_dir(cfg, arm, s) / f"val_epoch{epoch}.jsonl" for s in cfg["seeds"]] for arm in ("coconut", "residual")}
        if all(f.exists() for paths in files.values() for f in paths):
            c, r = (np.array([[float(row["correct"]) for row in sorted(read_rows(f), key=lambda row: row["id"])] for f in files[a]]).T
                    for a in ("coconut", "residual"))
            out.append({"study": study, "split": "val", "kind": "by epoch", "contrast": f"R − C after epoch {epoch} of the last stage"} | paired(r - c))
            if last:
                out += [{"study": study, "split": "val", "kind": "by epoch", "contrast": f"{name}: epoch {epoch} − epoch {epoch - 1} of the last stage"}
                        | paired(now - last[name]) for name, now in (("C", c), ("R", r))]
            last = {"C": c, "R": r}
    return out


def step_rows(study, runs, split, steps):
    """EM by the number of gold reasoning steps, averaged over seeds."""
    out = []
    for arm in ORDER:
        conds = [c for c in ["core"] + [f"K{k}" for k in runs.cfg["horizons"]] if runs.seeds((arm, c))]
        for label, low, high in STEPS if conds else []:
            keep = (steps >= low) & (steps <= high)
            row = {"study": study, "split": split, "arm": arm, "gold_steps": label, "questions": int(keep.sum())}
            out.append(row | {("normal run" if c == "core" else f"{c[1:]} slots"): 100 * runs.values(arm, c, runs.seeds((arm, c)))[keep].mean() for c in conds})
    return out


def question_rows(runs, records, columns):
    """One row per question. columns: (label, arm, seed, condition, also show the answer)."""
    out = []
    for i in sorted(records):
        r = records[i]
        row = {"id": i, "gold_steps": len(r["steps"]), "question": r["question"], "reference_steps": " ; ".join(r["steps"]), "gold": r["answer"]}
        for label, arm, seed, cond, show in columns:
            got = runs.rows[arm, seed, cond][i]
            row |= {f"{label} answer": got["prediction"], f"{label} answer nll": got["nll"]} if show else {}
            row[f"{label} correct"] = int(got["correct"])
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------ inside the slots


def geometry_rows(study, cfg):
    """Medians per slot. The update is z - x (GPT-2: also minus the position embedding), the carry is what it is added to."""
    out, root = [], WIDTH[cfg["model"]] ** 0.5
    for arm in ORDER:
        for (t,), rows in sorted(group(diagnostics(cfg, arm, "trace"), "t").items()):
            if t == 0:
                continue
            state = np.array([r["rms_s"] for r in rows])
            read = state / [r["a"] for r in rows]
            update = np.array([r["delta_norm"] for r in rows]) / root
            columns = {"state_rms": state, "input_rms": read, "update_rms": update,
                       "update_over_carry": update / (read if arm in ("coconut", "direction") else state)}
            if arm in ("residual", "residual_stopgrad"):  # s_next = s + update, so three lengths give the angle
                following = {(r["seed"], r["id"]): r["rms_s"] for r in diagnostics(cfg, arm, "trace") if r["t"] == t + 1}
                if following:
                    after = np.array([following[r["seed"], r["id"]] for r in rows])
                    columns["cos_update_state"] = (after**2 - state**2 - update**2) / (2 * state * update)
            columns |= {name: [r[key] for r in rows if key in r] for name, key in (
                ("orthogonal_update_q", "q"), ("input_turn_deg", "read_turn_deg"), ("state_turn_deg", "state_turn_deg"),
                ("cos_state_input", "cos_s_x"), ("answer_nll_if_stopped_here", "nll"))}
            out.append({"study": study, "arm": arm, "slot": t, "examples": len(rows), "trained_range": t <= trained_budget(cfg, arm)}
                       | {f"{name}{tail}": float(np.percentile(v, p)) for name, v in columns.items() if len(v)
                          for tail, p in (("", 50), ("_q25", 25), ("_q75", 75))})
    return out


def published_geometry_rows():
    """The same medians for the published GPT-2 Coconut, from the probe behind slot_tests.csv."""
    with gzip.open(HERE / SLOT_TESTS["gpt2_published"], "rt") as f:
        data = json.load(f)["coconut"]
    g = data["geometry"]
    return [{"study": "gpt2_published", "arm": "coconut", "slot": t + 1, "examples": len(data["ids"]), "trained_range": True,
             "state_rms": g["rms_s"][t], "update_over_carry": g["write_over_carry"][t]}
            | ({"input_turn_deg": g["turn"][t]} if t < 5 else {}) for t in range(6)]


def loss_rows(study, cfg):
    """Loss of the text after the slots (nats per question), and what replacing the slots adds to it."""
    out, kept = [], {}
    for arm in ORDER:
        rows = sorted(diagnostics(cfg, arm, "slots"), key=lambda r: r["id"])
        if rows:
            own = np.array([r["own"] for r in rows])
            kept[arm] = {"own slots": own} | {f"added by {label}": np.array([r[key] for r in rows]) - own for key, label in (
                ("none", "no slots"), ("swap", "another question's slots"), ("noise", "random inputs"))}
    if "coconut" in kept and "residual" in kept:
        kept["R − C"] = {k: kept["residual"][k] - kept["coconut"][k] for k in kept["coconut"]}
    for arm, columns in kept.items():
        for name, v in columns.items():
            low, high = interval(v)
            out.append({"study": study, "arm": arm, "measure": name, "nats_per_question": v.mean(), "ci_low": low, "ci_high": high})
    return out


def slot_test_rows():
    """Slots replaced one by one or jointly. Three sets of weights, among them the published GPT-2 Coconut."""
    out = []
    rename = {"own": "core", "none": "K0", "swap_all": "swap"}
    for weights, name in SLOT_TESTS.items():
        with gzip.open(HERE / name, "rt") as f:
            data = json.load(f)
        for arm, r in data.items():
            own = np.array(r["loss"]["own"])
            for cond, loss in r["loss"].items():
                cond_name = rename.get(cond, cond.replace("swap_after", "after"))
                added = np.array(loss) - own
                low, high = interval(added)
                em = 100 * np.mean(r["correct"][cond]) if "correct" in r else None  # stage 3 was scored on loss only
                out.append({"weights": weights, "arm": arm, "condition": cond, "meaning": meaning(arm, cond_name), "em_pct": em,
                            "text_loss": np.mean(loss), "added_loss": added.mean(), "ci_low": low, "ci_high": high})
    return out


# ------------------------------------------------------------------------------------------------------ figures


def axes_grid(*shape, size, **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "axes.titlesize": 9.5, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(*shape, figsize=size, constrained_layout=True, squeeze=False, **kwargs)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    return fig, axes


STYLE = {"coconut": dict(color=BLUE, marker="o"), "residual": dict(color=ORANGE, marker="s")}
LINE = dict(linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=0.8)


def save(fig, handles, name):
    fig.legend(*handles, loc="outside upper left", ncols=4, frameon=False, fontsize=9)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / name, dpi=170)


def slots_figure(runs, steps):
    """GPT-2: accuracy by slots used, for two- and three-step questions, and with single slots made useless."""
    fig, (axes,) = axes_grid(1, 4, size=(12.5, 3.4))

    def draw(ax, xs, conds, title, xlabel, top, keep=slice(None)):
        for arm in STYLE:
            ax.plot(xs, [100 * runs.values(arm, c, [17])[keep].mean() for c in conds], label=NAMES[arm], **STYLE[arm], **LINE)
        ax.set(title=title, xlabel=xlabel, ylim=(0, top), xticks=xs)

    used = [0, 1, 2, 4, 6]
    for ax, n in zip(axes, (2, 3)):
        keep = steps == n
        draw(ax, used, [f"K{k}" for k in used], f"{n}-step questions (n = {keep.sum()})", "slots used before answering", 45, keep)
    slots = list(range(1, 7))
    draw(axes[2], slots, ["replay"] + [f"hold_{t}" for t in range(2, 6)] + ["core"], "Slots after t repeat slot t's input", "slot t (6 = normal run)", 30)
    draw(axes[3], slots, [f"swap_{t}" for t in slots], "Slot t gets another question's input", "slot t", 30)
    axes[0].set_ylabel("exact match (%)")
    save(fig, axes[0].get_legend_handles_labels(), "slots_gpt2.png")


def geometry_figure(rows):
    """State size, relative update and turn of the input by slot, on GPT-2 and on Qwen."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, axes = axes_grid(2, 3, size=(10.5, 5.6))
    panels = [("state_rms", "raw state (RMS, log)"), ("update_over_carry", "update ÷ carry (log)"), ("input_turn_deg", "turn to next input (°)")]
    for line, (study, name) in zip(axes, (("gpt2_main", "GPT-2"), ("gsm_main", "Qwen-0.5B"))):
        for ax, (key, title) in zip(line, panels):
            for arm in STYLE:
                part = [r for r in rows if r["study"] == study and r["arm"] == arm and r["trained_range"] and key in r]
                part = part[:5] if key == "input_turn_deg" else part  # the state after slot 6 is never read
                x = [r["slot"] for r in part]
                ax.fill_between(x, [r[f"{key}_q25"] for r in part], [r[f"{key}_q75"] for r in part], color=STYLE[arm]["color"], alpha=0.15, lw=0)
                ax.plot(x, [r[key] for r in part], label=NAMES[arm], **STYLE[arm], **LINE)
            ax.set(title=f"{name}: {title}", xticks=range(1, 7), xlabel="slot", xlim=(0.75, 6.25))
            if key == "input_turn_deg":
                ax.set_ylim(0, 48)
            else:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
    save(fig, axes[0, 0].get_legend_handles_labels(), "state_by_slot.png")


def training_figure(use):
    """How much a wrong question's slots cost while training: Qwen against GPT-2, then C against R on GPT-2."""
    fig, (axes,) = axes_grid(1, 2, size=(10.5, 3.5), sharey=True, width_ratios=[1, 1.7])

    def line(study, arm):
        part = [r for r in use if r["study"] == study and r["arm"] == arm]
        return [r["examples_seen"] / 1000 for r in part], [r["added_by_swap"] for r in part]

    small = LINE | {"markersize": 4.5}
    for study in ("stage1_base", "stage1_size", "stage1_lr", "stage1_both"):
        axes[0].plot(*line(study, "coconut"), color=MUTED, linewidth=1.5)
    axes[0].plot(*line("gpt2_stage1", "coconut"), label=NAMES["coconut"], **STYLE["coconut"], **small)
    axes[0].annotate("GPT-2", (60, 1.75), color=INK)
    axes[0].annotate("Qwen2.5-0.5B, four recipes", (30, 0.12), color=INK)
    axes[0].set(title="First latent stage, same rows", xlabel="training examples (thousands)", ylabel="extra loss with another\nquestion's slots (nats)", ylim=(-0.2, 4))
    for arm in STYLE:
        axes[1].plot(*line("gpt2_main", arm), label=NAMES[arm], **STYLE[arm], **small)
    for stage, name in enumerate(("1 step hidden,\n2 slots", "2 hidden,\n4 slots", "3 hidden,\n6 slots", "all hidden, 6 slots (2 epochs)")):
        axes[1].axvline(stage * 385.62, color=GRID, linewidth=1.2)
        axes[1].annotate(name, (stage * 385.62 + 12, 3.98), va="top", fontsize=8, color=MUTED)
    axes[1].set(title="GPT-2, full curriculum", xlabel="training examples (thousands)")
    save(fig, axes[1].get_legend_handles_labels(), "slot_use_in_training.png")


def main():
    tables = {name: [] for name in ("accuracy", "contrasts", "by_steps", "slot_geometry", "slot_loss")}
    tables["settings"] = setting_rows()
    tables["runs"], tables["validation_by_stage"], tables["training_log"], tables["slot_use_in_training"] = run_rows()
    tables["slot_tests"] = slot_test_rows()
    records = {split: {r["id"]: r for r in read_rows(RECORDS / "gsm_aug" / f"{split}.jsonl")} for split in ("val", "test")}
    steps = {split: np.array([len(rows[i]["steps"]) for i in sorted(rows)]) for split, rows in records.items()}
    seen, loaded = set(), {}
    for study, reported in STUDIES.items():
        cfg = load_config(ROOT / "configs" / f"{study}.yaml")
        for split in ("val", "test"):
            runs = Runs(cfg, split)
            tables["accuracy"] += accuracy_rows(runs, split, seen)
            if split == reported:
                loaded[study] = runs
                tables["contrasts"] += contrast_rows(study, runs, split, steps[split]) + epoch_rows(study, cfg)
                tables["by_steps"] += step_rows(study, runs, split, steps[split])
        tables["slot_geometry"] += geometry_rows(study, cfg)
        tables["slot_loss"] += loss_rows(study, cfg)

    tables["slot_geometry"] += published_geometry_rows()

    gpt2 = [("CoT", "warmup", "core", True), ("C", "coconut", "core", True), ("R", "residual", "core", True)]
    for label, cond in (("no slots", "K0"), ("2 slots", "K2"), ("4 slots", "K4"), ("another question's slots", "swap"), ("slot 2 repeated", "hold_2")):
        gpt2 += [("C " + label, "coconut", cond, cond == "hold_2"), ("R " + label, "residual", cond, cond == "hold_2")]
    tables["questions_gpt2_val"] = question_rows(loaded["gpt2_main"], records["val"], [(n, arm, 17, c, show) for n, arm, c, show in gpt2])
    for arm in ("coconut", "residual"):  # traced on 256 of the 500 questions
        turns = group([r for r in diagnostics(loaded["gpt2_main"].cfg, arm, "trace") if r["t"] in (3, 4, 5)], "id")
        for row in tables["questions_gpt2_val"]:
            rows = turns.get((row["id"],))
            row[f"{SHORT[arm]} mean turn after slots 3-5 (deg)"] = np.mean([r["read_turn_deg"] for r in rows]) if rows else None
    qwen = [(f"{SHORT[arm]} s{s}", arm, s, "core", arm in ("warmup", "coconut", "residual")) for arm in SHORT for s in (17, 29, 43)]
    qwen += [(f"{SHORT[arm]} no slots s{s}", arm, s, "K0", False) for arm in ("coconut", "residual") for s in (17, 29, 43)]
    tables["questions_qwen_test"] = question_rows(loaded["gsm_main"], records["test"], qwen)

    (HERE / "tables").mkdir(exist_ok=True)
    for name, rows in tables.items():
        rounded = [{k: float(f"{v:.6g}") if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows]
        write_csv(HERE / "tables" / f"{name}.csv", rounded)
        print(f"tables/{name}.csv  {len(rows)} rows")
    slots_figure(loaded["gpt2_main"], steps["val"])
    geometry_figure(tables["slot_geometry"])
    training_figure(tables["slot_use_in_training"])


if __name__ == "__main__":
    main()
