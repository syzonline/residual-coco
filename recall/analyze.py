"""Reports of the restricted-recall study from saved predictions. Needs no GPU, no weights and no download.

    python -m recall.analyze                                   # every study and split that has predictions
    python -m recall.analyze --study static edits --split val

Writes results/recall/<study>/<split>/: report.md, every table as CSV, figures and predictions.csv.gz. Differences are paired by
document, question, seed and budget. Intervals come from 10,000 bootstrap draws of documents within each load, or of whole SQuAD
articles, with all seeds and variants of a document together. Runs that do not exist are listed as missing.
"""

import argparse
import csv
import gzip
import io
import json
from functools import lru_cache

import numpy as np

from analyze import table, write_csv
from config import ROOT, read_rows
from recall.data import CHANGES, EVENT_STEPS, TRANSITIONS, WORLDS, load_rows
from recall.model import CARRY_ARMS
from recall.removal import SCALED
from recall.runs import cells, folder, load, report_dir, start_folder

STUDIES = ("static", "static_k2", "static_k6", "static_long", "static_own", "static_pretrained", "edits", "series", "series_again", "short_squad", "short_squad_d2",
           "squad_paragraph")
FIRST_TRAINING = {"series_again": "series"}  # the study with the same arms, seeds and evaluation documents, but other training documents
C, R, DECAY, FIRST = "coconut", "residual", "residual_step_decay", "residual_first"
SHORT = {C: "C", R: "R", DECAY: "StepDecay", FIRST: "First", "identity": "Identity", "direct": "Direct", "question_only": "Question only",
         "pause": "Pause", "gist": "Gist", "rmt": "RMT"}
PAIRS = ((R, C), (DECAY, C), (DECAY, R), (FIRST, C), ("identity", C), ("identity", R))
DRAWS = 10000


# ------------------------------------------------------------------------------------------------ paired statistics


@lru_cache(maxsize=16)
def resampled(n, stream):
    """(draws, n) weights of a bootstrap over n documents. The same draws serve every quantity, so differences stay paired."""
    return np.random.default_rng([2026, stream]).multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(np.float32) / n


class Loads:
    """Documents grouped by load. Statistics are means over loads with equal weight, and resampling stays within a load."""

    def __init__(self, loads, chosen):
        self.rows = {n: np.flatnonzero(loads == n) for n in chosen}

    def mean(self, values):
        return np.mean([values[rows].mean(0) for rows in self.rows.values()], axis=0)

    def interval(self, values):
        """95% interval of `mean` for each column of (documents, columns)."""
        draws = np.mean([resampled(len(rows), n) @ values[rows].astype(np.float32) for n, rows in self.rows.items()], axis=0)
        return np.percentile(draws, [2.5, 97.5], axis=0)


class Articles:
    """Questions grouped by article. Whole articles are resampled."""

    def __init__(self, articles):
        self.index = np.unique(articles, return_inverse=True)[1]
        self.rows = {"all": np.arange(len(self.index))}

    def mean(self, values):
        return values.mean(0)

    def interval(self, values):
        n = self.index.max() + 1
        totals = np.stack([np.bincount(self.index, column, n) for column in values.T], 1)
        weights = resampled(n, 0)
        return np.percentile(weights @ totals / (weights @ np.bincount(self.index, minlength=n))[:, None], [2.5, 97.5], axis=0)


def summary(group, scores, scale=100):
    """Mean, interval and one mean per seed of (documents, seeds) scores."""
    low, high = group.interval(scores.mean(1, keepdims=True))[:, 0] * scale
    per_seed = group.mean(scores) * scale
    return {"mean": float(per_seed.mean()), "low": float(low), "high": float(high), "per_seed": per_seed}


def cell(found, signed=False, digits=1):
    return "–" if found is None else f"{found['mean']:{'+' if signed else ''}.{digits}f} [{found['low']:.{digits}f}, {found['high']:.{digits}f}]"


def difference(group, a, b, scale=100):
    """Paired difference of two (documents, seeds) score matrices as report columns."""
    found = summary(group, a - b, scale)
    kept = np.concatenate(list(group.rows.values()))
    gap = (a - b)[kept].mean(1).round(9)  # without the rounding, a tie of two averaged rates can end at 1e-17 and count as a win
    sd = float(found["per_seed"].std(ddof=1)) if len(found["per_seed"]) > 1 else None
    return {"seeds": a.shape[1], "difference": found["mean"], "95% CI": f"[{found['low']:.1f}, {found['high']:.1f}]", "low": found["low"],
            "high": found["high"], "per seed": " / ".join(f"{d:+.1f}" for d in found["per_seed"]), "seed SD": sd,
            "documents where first is better": int((gap > 0).sum()), "second is better": int((gap < 0).sum()), "documents": len(kept)}


# ------------------------------------------------------------------------------------------------------ saved runs


class Study:
    def __init__(self, name, split):
        self.name, self.split, self.cfg = name, split, load(ROOT / "configs" / f"recall_{name}.yaml")
        self.cells, self.data = cells(self.cfg), {}
        for access, arm in self.cells:
            for seed in self.cfg["seeds"]:
                path = folder(self.cfg, access, arm, seed) / "eval" / split
                if path.with_suffix(".npz").exists():
                    self.data[access, arm, seed] = dict(np.load(path.with_suffix(".npz")))
                elif path.with_suffix(".jsonl").exists():
                    self.data[access, arm, seed] = read_rows(path.with_suffix(".jsonl"))
        self.rows = load_rows(self.cfg["task"], split) if self.data else []

    def seeds(self, *arms):
        """Seeds for which every (access, arm) exists."""
        return [s for s in self.cfg["seeds"] if all((*a, s) in self.data for a in arms)]

    def matched(self):
        """(access, first arm, second arm, common seeds) of every difference that the finished runs allow."""
        for access in dict.fromkeys(x for x, _ in self.cells):
            for a, b in PAIRS:
                seeds = self.seeds((access, a), (access, b)) if {(access, a), (access, b)} <= set(self.cells) else []
                if seeds:
                    yield access, a, b, seeds

    def facts(self, access, arm, seed):
        path = folder(self.cfg, access, arm, seed)
        return [json.loads((path / f).read_text()) if (path / f).exists() else None for f in ("run.json", "selection.json")]

    def run_table(self):
        out = []
        for access, arm in self.cells:
            for seed in self.cfg["seeds"]:
                about, done = self.facts(access, arm, seed)
                wanted = seed == self.cfg["seeds"][0] or arm in self.cfg.get("core", {}).get(access, [])
                if not about and not wanted:
                    continue
                row = {"access": access, "arm": SHORT[arm], "seed": seed, "status": "missing"}
                if about:
                    row |= {"status": "in training", "precision": about["config"]["precision"], "device": about["device"], "commit": (about["commit"] or "")[:7]}
                if done:
                    scores = [100 * e["score"] for e in done["epochs"]]
                    scored = "done" if (access, arm, seed) in self.data else f"trained, not scored on {self.split}"
                    row |= {"status": scored, "validation score by epoch": " / ".join(f"{s:.1f}" for s in scores),
                            "chosen epoch": done["selected"]["epoch"], "updates": done["updates"], "hours": round(done["train_seconds"] / 3600, 2),
                            "peak memory, GB": round(done["peak_memory_gb"], 1) if done["peak_memory_gb"] else None}
                    if "again" in done["epochs"][0]:
                        row |= {f"five changes to one fact, by epoch: {k}": " / ".join(f"{100 * e['again'][i]:.1f}" for e in done["epochs"])
                                for i, k in enumerate(("both right", "last value"))}
                out.append(row)
        return out


# ------------------------------------------------------------------------------------------- task 1: delayed recall


class Static(Study):
    def __init__(self, name, split):
        super().__init__(name, split)
        if not self.data:
            return
        self.loads = np.array([r["load"] for r in self.rows])
        asked = [r["queries"] + [-1] * (4 - len(r["queries"])) for r in self.rows]
        self.position = np.array(asked)
        self.gold = np.array([[r["values"][i] if i >= 0 else -2 for i in q] for r, q in zip(self.rows, asked)])
        self.twin_gold = self.gold[:, :2].copy()
        self.twin_gold[:, 0] = [r["new_value"] for r in self.rows]
        self.inside = np.zeros((len(self.rows), 50300), bool)  # which tokens are values of the document
        for i, r in enumerate(self.rows):
            self.inside[i, r["values"]] = True
        self.main = Loads(self.loads, self.cfg["primary_loads"])

    def budgets(self, key, name="uncued"):
        return self.data[key][f"{name}.budgets"].tolist()

    def scores(self, access, arm, seeds, K, name="uncued", kind="correct"):
        """(documents, seeds): the mean over the queries of each document. Arms without slots have one value for every budget."""
        out = []
        for s in seeds:
            d, budgets = self.data[access, arm, s], self.budgets((access, arm, s), name)
            b = budgets.index(K) if K in budgets else 0
            pred, gold = d[f"{name}.pred"][..., b], self.twin_gold if name == "twin" else self.gold[:, : d[f"{name}.pred"].shape[1]]
            if kind == "nll":
                values = d[f"{name}.nll"][..., b].astype(float)
            elif kind == "inside":
                values = np.take_along_axis(self.inside, np.maximum(pred, 0), 1).astype(float)
            else:
                values = (pred == gold).astype(float)
            out.append(np.nanmean(np.where(gold == -2, np.nan, values), 1))
        return np.stack(out, 1)

    def slots(self, access, arm):
        """Budgets with separate results, or one placeholder for arms without slots."""
        return self.cfg["budgets"] if arm not in ("direct", "question_only", "identity") else [self.cfg["primary_budget"]]


def static_tables(study):
    K0, budgets, out = study.cfg["primary_budget"], study.cfg["budgets"], {}
    present = [c for c in study.cells if study.seeds(c)]
    recall, by_load, cues, content, places, readouts, crossed, shared = [], [], [], [], [], [], [], []
    for access, arm in present:
        seeds, name = study.seeds((access, arm)), {"access": access, "arm": SHORT[arm]}
        score = lambda K, **kw: study.scores(access, arm, seeds, K, **kw)
        steps = study.slots(access, arm)
        found = {K: summary(study.main, score(K)) for K in steps}
        extra = [K for K in study.budgets((access, arm, seeds[0])) if K not in budgets]
        row = name | {"seeds": len(seeds)} | {f"K={K}": found[K]["mean"] if K in found else None for K in budgets}
        row |= {f"K={K}, not trained": float(study.main.mean(score(K)).mean() * 100) for K in extra}
        top = found[K0]
        row |= {f"95% CI at K={K0}": f"[{top['low']:.1f}, {top['high']:.1f}]", f"per seed at K={K0}": " / ".join(f"{v:.1f}" for v in top["per_seed"]),
                "answer NLL": float(study.main.mean(score(K0, kind="nll")).mean()),
                "answer is a value of the document": float(study.main.mean(score(K0, kind="inside")).mean() * 100)}
        recall.append(row)
        for n in np.unique(study.loads):
            one = Loads(study.loads, [n])
            for K in steps:
                right = summary(one, score(K))
                member = float(one.mean(score(K, kind="inside")).mean() * 100)
                by_load.append(name | {"K": K if len(steps) > 1 else "any", "N": int(n), "recall": right["mean"], "low": right["low"], "high": right["high"],
                                       "other value of the document": member - right["mean"], "not in the document": 100 - member,
                                       "answer NLL": float(one.mean(score(K, kind="nll")).mean()), "documents": len(one.rows[n]), "seeds": len(seeds)})
        cues.append(cue_row(study, access, arm, seeds, name, K0))
        content.append(content_row(study, access, arm, seeds, name, K0))
        places += place_rows(study, access, arm, seeds, name, K0)
        if "slots_only.pred" in study.data[access, arm, seeds[0]]:
            whole, cut = study.scores(access, arm, seeds, K0, "uncued"), study.scores(access, arm, seeds, K0, "slots_only")
            first = np.stack([(study.data[access, arm, s]["uncued.pred"][:, 0, budgets.index(K0)] == study.gold[:, 0]).astype(float) for s in seeds], 1)
            readouts.append(name | {"seeds": len(seeds), "reader sees everything": float(study.main.mean(first).mean() * 100),
                                    "same writer, reader sees the slots only": cell(summary(study.main, cut))})
        for other in CARRY_ARMS:
            if f"run_as_{other}.pred" in study.data[access, arm, seeds[0]]:
                crossed.append(name | {"run with the rule of": SHORT[other], "seeds": len(seeds)} | {
                    f"K={K}": float(study.main.mean(study.scores(access, arm, seeds, K, f"run_as_{other}")).mean() * 100) for K in budgets})
        if all("shared.pred" in study.data[access, arm, s] for s in seeds):
            own, mean = (target(study, access, arm, seeds, K0, c) for c in ("uncued", "shared"))
            shared.append(name | {"seeds": len(seeds), f"as trained, K={K0}": float(study.main.mean(own).mean() * 100)} | {
                f"mean updates, K={K}": float(study.main.mean(target(study, access, arm, seeds, K, "shared")).mean() * 100) for K in budgets if K > 1}
                | {f"mean updates − as trained, K={K0}": cell(summary(study.main, mean - own), True)})
    out |= {"recall": recall, "by_load": by_load, "contrasts": static_contrasts(study), "cues": cues, "content": content, "positions": places,
            "readout": readouts, "other_rules": crossed, "shared_updates": shared, "document_part": part_rows(study), **start_rows(study), "motion": motion_rows(study)}
    return out


def start_rows(study):
    """The weights before the main training, always on validation. A start of one arm is scored with the rule of that arm only."""
    start, out = study.cfg.get("start") or {}, []
    for seed in study.cfg["seeds"] if start and study.split == "val" else ():
        for arm in [a for _, a in study.cells] if start.get("own") else [None]:
            path = start_folder(seed, arm) / "carry.json"
            for rule, by_slots in (json.loads(path.read_text()) if path.exists() else {}).items():
                if arm in (None, rule):
                    out.append({"rule": SHORT[rule], "seed": seed} | {f"K={K}": 100 * float(np.mean([r[str(n)] for n in study.cfg["primary_loads"]])) for K, r in by_slots.items()})
    return {"own_start" if start.get("own") else "start": out}


def static_contrasts(study):
    """Differences at every budget, and the difference in the change from one slot to six."""
    K0, out = study.cfg["primary_budget"], []
    for access, a, b, seeds in study.matched():
        name = {"access": access, "difference": f"{SHORT[a]} − {SHORT[b]}"}
        get = lambda arm, K, **kw: study.scores(access, arm, seeds, K, **kw)
        for K in study.cfg["budgets"]:
            out.append(name | {"K": str(K)} | renamed(difference(study.main, get(a, K), get(b, K)), "recall, points")
                       | {"answer NLL": cell(summary(study.main, get(a, K, kind="nll") - get(b, K, kind="nll"), 1), True, 2)})
        if "identity" not in (a, b) and min(study.cfg["budgets"]) == 1 < K0:
            out.append(name | {"K": f"change from 1 to {K0}"} | renamed(difference(study.main, get(a, K0) - get(a, 1), get(b, K0) - get(b, 1)), "recall, points"))
    return out


def renamed(found, label="points"):
    return {label if k == "difference" else k: v for k, v in found.items()}


def target(study, access, arm, seeds, K, name, gold=None, query=0):
    """(documents, seeds) for one query of each document, where a missing query counts as nan."""
    out = []
    for s in seeds:
        d, budgets = study.data[access, arm, s], study.budgets((access, arm, s), name) if name != "swapped" else [K]
        pred = d[f"{name}.pred"][:, query, budgets.index(K) if K in budgets else 0]
        out.append(pred == (study.gold[:, query] if gold is None else gold))
    return np.stack(out, 1).astype(float)


def cue_row(study, access, arm, seeds, name, K):
    """The same target query with and without a cue before the records."""
    get = {c: target(study, access, arm, seeds, K, c) for c in ("uncued", "cued", "wrong_cue", "uncued_filler", "cued_filler")}
    mean = lambda c: float(study.main.mean(get[c]).mean() * 100)
    return name | {"seeds": len(seeds), "no cue": mean("uncued"), "cue": mean("cued"), "wrong cue": mean("wrong_cue"),
                   "cue − no cue": cell(summary(study.main, get["cued"] - get["uncued"]), True), "no cue, filled to 32 records": mean("uncued_filler"),
                   "cue, filled to 32 records": mean("cued_filler")}


def content_row(study, access, arm, seeds, name, K):
    """Twins: one value of the document is replaced, and both facts are asked for in both worlds. Loads of two or more."""
    old, new = study.gold[:, 0], study.twin_gold[:, 0]
    here, there = target(study, access, arm, seeds, K, "uncued"), target(study, access, arm, seeds, K, "twin", new)
    stay = target(study, access, arm, seeds, K, "uncued", query=1) * target(study, access, arm, seeds, K, "twin", study.gold[:, 1], query=1)
    kept_old = target(study, access, arm, seeds, K, "twin", old)
    mean = lambda x: float(study.main.mean(x).mean() * 100)
    row = name | {"seeds": len(seeds), "edited fact right in both worlds": mean(here * there), "answers the old value in the edited world": mean(kept_old),
                  "other fact right in both worlds": mean(stay)}
    if "swapped.pred" in study.data[access, arm, seeds[0]]:
        row["memory of another document"] = mean(target(study, access, arm, seeds, K, "swapped"))
    return row | {"intact memory": mean(here)}


def place_rows(study, access, arm, seeds, name, K):
    """Recall by the place of the asked record, for documents of four or more."""
    out = []
    for n in (n for n in np.unique(study.loads).tolist() if n >= 4):
        rows = np.flatnonzero(study.loads == n)
        third = np.minimum(study.position[rows] * 3 // n, 2)
        right = np.mean([study.data[access, arm, s]["uncued.pred"][rows][..., b] == study.gold[rows] for s in seeds
                         for b in [study.budgets((access, arm, s)).index(K)]], axis=0)
        last = study.position[rows] == n - 1
        out.append(name | {"N": n} | {label: float(100 * right[third == i].mean()) for i, label in enumerate(("first third", "middle third", "last third"))}
                   | {"last record": float(100 * right[last].mean())})
    return out


def movement(study, access, arm, name="motion"):
    """The numbers of evaluate.motion, (seeds x documents, slots, numbers), for the primary loads and up to the primary budget."""
    chosen = np.isin(study.loads, study.cfg["primary_loads"])
    return np.concatenate([study.data[access, arm, s][name][chosen, : study.cfg["primary_budget"]] for s in study.seeds((access, arm))])


def motion_rows(study, name="motion"):
    """Medians over documents and seeds of everything that evaluate.motion saves."""
    names = ("size of the state", "size of z - x", "turn of the next input, degrees", "document part of the state", "document part of the update",
             "document part, cosine with slot 1")
    out = []
    for access, arm in study.cells:
        if arm in CARRY_ARMS and study.seeds((access, arm)):
            for t, m in enumerate(np.median(movement(study, access, arm, name), 0)):
                out.append({"access": access, "arm": SHORT[arm], "slot": t + 1} | {k: None if np.isnan(v) else float(v) for k, v in zip(names, m)})
    return out


def part_rows(study, name="motion"):
    """The document part of the state in one line per arm: how much of the first one is left, and how much each transition writes."""
    out = []
    for access, arm in study.cells:
        if arm in CARRY_ARMS and study.seeds((access, arm)):
            m = movement(study, access, arm, name)
            cosine, ratio = np.median(m[:, 1:, 5], 0), np.median(m[:, :-1, 4] / m[:, :-1, 3], 0)
            out.append({"access": access, "arm": SHORT[arm], "seeds": len(study.seeds((access, arm))),
                        f"cosine with slot 1, at slots 2 to {len(m[0])}": " / ".join(f"{v:.2f}" for v in cosine),
                        f"size of the update, after slots 1 to {len(ratio)}": " / ".join(f"{v:.2f}" for v in ratio)})
    return out


# --------------------------------------------------------------------------------------------- task 2: timed edits


class Edits(Study):
    def __init__(self, name, split):
        super().__init__(name, split)
        if not self.data:
            return
        pick = lambda which: np.array([r["values"][r[which]] for r in self.rows])
        self.loads, self.new, self.twin = (np.array([r[k] for r in self.rows]) for k in ("load", "new", "twin"))
        self.a_old, self.b_old = pick("a"), pick("b")
        self.inside = np.zeros((len(self.rows), 50300), bool)
        for i, r in enumerate(self.rows):
            self.inside[i, r["values"]] = True
        self.main = Loads(self.loads, self.cfg["primary_loads"])

    def predictions(self, access, arm, seeds, name, world=None, t=None):
        """(documents, seeds, roles) token ids."""
        got = np.stack([self.data[access, arm, s][f"{name}.pred"] for s in seeds], 1)
        return got if world is None else got[:, :, WORLDS.index(world), EVENT_STEPS.index(t)]

    def rates(self, pred):
        """Keep, update, stale and joint of the target edit, as (documents, seeds) matrices."""
        a, b, old = pred[..., 0] == self.a_old[:, None], pred[..., 1] == self.new[:, None], pred[..., 1] == self.b_old[:, None]
        return {"keep": a.astype(float), "update": b.astype(float), "stale": old.astype(float), "joint": (a & b).astype(float)}


RATES = ("keep", "update", "stale", "joint")


def edit_tables(study):
    t0, out = study.cfg["primary_step"], {k: [] for k in ("rates", "by_step_and_load", "contrasts", "errors", "controls", "forced", "shared_updates")}
    member = lambda pred: np.stack([study.inside[np.arange(len(pred)), p] for p in pred.T], 1)
    for access, arm in study.cells:
        seeds = study.seeds((access, arm))
        if not seeds:
            continue
        name = {"access": access, "arm": SHORT[arm]}
        main = study.predictions(access, arm, seeds, "worlds", "target", t0)
        found = study.rates(main)
        out["rates"].append(name | {"seeds": len(seeds)} | {k: cell(summary(study.main, v)) for k, v in found.items()}
                            | {"joint per seed": " / ".join(f"{v:.1f}" for v in summary(study.main, found["joint"])["per_seed"])})
        for t in EVENT_STEPS:
            rates = study.rates(study.predictions(access, arm, seeds, "worlds", "target", t))
            for group, label in [(study.main, "mean")] + [(Loads(study.loads, [n]), str(n)) for n in study.cfg["primary_loads"]]:
                out["by_step_and_load"].append(name | {"event before slot": t, "N": label} | {k: float(group.mean(v).mean() * 100) for k, v in rates.items()})
        a, b = main[..., 0], main[..., 1]
        mean = lambda x: float(study.main.mean(x.astype(float)).mean() * 100)
        is_a, new, old_b = a == study.a_old[:, None], study.new[:, None], study.b_old[:, None]
        out["errors"].append(name | {
            "kept fact: right": mean(is_a), "kept fact: new value of the event": mean(a == new), "kept fact: other value of the document": mean(member(a) & ~is_a),
            "kept fact: anything else": mean(~member(a) & (a != new)), "edited fact: right": mean(b == new), "edited fact: old value": mean(b == old_b),
            "edited fact: value of another key": mean(member(b) & (b != old_b)), "edited fact: anything else": mean(~member(b) & (b != new))})
        other, same, twin = (study.predictions(access, arm, seeds, "worlds", w, t0) for w in ("other", "reaffirm", "twin"))
        before = study.predictions(access, arm, seeds, "no_event")
        row = name | {
            "seeds": len(seeds), "other key edited: B still right": mean(other[..., 1] == old_b), "other key edited: B answered with the new value": mean(other[..., 1] == new),
            "value repeated: B right": mean(same[..., 1] == old_b), "A right in both worlds of the twin": mean(is_a & (twin[..., 0] == study.twin[:, None])),
            "without an event: A right": mean(before[..., 0] == study.a_old[:, None]), "without an event: B right": mean(before[..., 1] == old_b),
            "answer to A changed by the edit of B": mean(before[..., 0] != a), "answer to B changed by the edit of another key": mean(before[..., 1] != other[..., 1])}
        if "swapped.pred" in study.data[access, arm, seeds[0]]:
            foreign = study.rates(study.predictions(access, arm, seeds, "swapped"))
            row["joint with the memory of another document"] = mean(foreign["joint"])
        out["controls"].append(row)
        if arm in CARRY_ARMS:
            for label, which in (("as trained", None), ("0 at the event", "alpha0"), ("1 at the event", "alpha1"), ("1 at the four other steps", "carry_rest")):
                pred = main if which is None else study.predictions(access, arm, seeds, which)
                out["forced"].append(name | {"carry": label, "seeds": len(seeds)} | {k: mean(v) for k, v in study.rates(pred).items()})
        if all("shared_event.pred" in study.data[access, arm, s] for s in seeds):
            for label, pred in (("nowhere, as trained", main), ("at the four steps without an event", study.predictions(access, arm, seeds, "shared_rest")),
                                ("at the event only", study.predictions(access, arm, seeds, "shared_event"))):
                out["shared_updates"].append(name | {"mean update used": label, "seeds": len(seeds)} | {k: mean(v) for k, v in study.rates(pred).items()})
    for access, a, b, seeds in study.matched():
        first, second = (study.rates(study.predictions(access, arm, seeds, "worlds", "target", t0)) for arm in (a, b))
        out["contrasts"] += [{"access": access, "difference": f"{SHORT[a]} − {SHORT[b]}", "rate": k} | renamed(difference(study.main, first[k], second[k])) for k in RATES]
    return out | {"document_part": part_rows(study), "motion": motion_rows(study)}


# -------------------------------------------------------------------------------- task 3: several changes in a row


class Series(Study):
    """The last axis of all answers is the fact: 0 never changes, t can change at transition t."""

    def __init__(self, name, split):
        super().__init__(name, split)
        self.before = Series(FIRST_TRAINING[name], split) if name in FIRST_TRAINING else None
        if not self.data:
            return
        self.loads, self.turns = np.array([r["load"] for r in self.rows]), np.array([r["turns"] for r in self.rows])
        self.first = self.turns[:, 0]  # the fact that changes in every world
        self.rank = np.insert(np.argsort(self.turns, 1), 0, TRANSITIONS, 1)  # n changes are those of the facts with rank < n
        self.old = np.array([[r["values"][i] for i in (r["a"], *r["changed"])] for r in self.rows])
        self.new = np.array([[-1, *r["new"]] for r in self.rows])
        self.main = Loads(self.loads, self.cfg["primary_loads"])

    def answers(self, access, arm, seeds, name, world=0):
        """(documents, seeds, facts) token ids."""
        return np.stack([self.data[access, arm, s][f"{name}.pred"][:, world] for s in seeds], 1)

    def several(self, access, arm, seeds, n, name="several"):
        return self.answers(access, arm, seeds, name, (0, *CHANGES).index(n))

    def right(self, pred, n):
        return pred == np.where(self.rank < n, self.new, self.old)[:, None]

    def rates(self, pred, n):
        """(documents, seeds) matrices for n changes to n facts. The untouched and the changed fact are the same ones in every world.

        `all facts` is the share of the whole document that is right. The untouched facts that were asked stand for all untouched ones.
        """
        right, touched, loads = self.right(pred, n), (self.rank < n)[:, None], self.loads[:, None]
        untouched = (right & ~touched).sum(2) / (~touched).sum(2)
        out = {"kept": right[..., 0], "all facts": ((loads - n) * untouched + (right & touched).sum(2)) / loads}
        if n:
            changed = pick(right, self.first)
            out |= {"changed": changed, "old value": pick(pred, self.first) == pick(self.old, self.first)[:, None], "both right": right[..., 0] & changed}
        return {k: v.astype(float) for k, v in out.items()}

    def versions(self, access, arm, seeds, n):
        """After n changes to one fact, the one whose turn comes last: which of its values is the answer?"""
        turns = np.sort(self.turns[:, :n], 1)[:, ::-1]  # newest first
        asked = pick(self.answers(access, arm, seeds, "again", CHANGES[1:].index(n)), turns[:, 0])
        values = np.concatenate([np.take_along_axis(self.new, turns, 1), pick(self.old, turns[:, 0])[:, None]], 1)
        found = asked[..., None] == values[:, None]
        return dict(zip((*VERSIONS[:n], *VERSIONS[-2:]), np.moveaxis(np.concatenate([found, ~found.any(2, keepdims=True)], 2), 2, 0)))

    def again(self, access, arm, seeds, n):
        """The rates for these documents. The last one belongs to the world where the earlier changes hit other facts. It ends with the same event."""
        found, kept = self.versions(access, arm, seeds, n), self.answers(access, arm, seeds, "again", CHANGES[1:].index(n))[..., 0] == self.old[:, :1]
        right = found["last value"]
        out = {"last value": right, "earlier value": ~(right | found["none of these"]), "kept": kept, "both right": right & kept,
               "last value, earlier changes on other facts": pick(self.right(self.several(access, arm, seeds, n), n), self.turns[:, :n].max(1))}
        return {k: v.astype(float) for k, v in out.items()}


def pick(values, fact):
    """values[i, ..., fact[i]] for every document i."""
    return np.take_along_axis(values, fact.reshape(-1, *[1] * (values.ndim - 1)), -1)[..., 0]


SERIES_RATES = ("kept", "changed", "old value", "both right", "all facts")
VERSIONS = ("last value", "1 before it", "2 before it", "3 before it", "4 before it", "value in the document", "none of these")


def series_tables(study):
    out = {"trainings": training_rows(study), "late": late_rows(study), "removal": removal_rows(study), "strength": strength_rows(study)} if study.before else {}
    out |= {k: [] for k in ("changes", "contrasts", "by_time", "time_contrasts", "again", "again_contrasts", "again_values", "wrong_answers", "other_rules", "one_update", "by_load")}
    mean, times = lambda x: float(study.main.mean(x.astype(float)).mean() * 100), range(1 + TRANSITIONS)
    for access, arm in study.cells:
        seeds = study.seeds((access, arm))
        if not seeds:
            continue
        name, saved = {"access": access, "arm": SHORT[arm], "seeds": len(seeds)}, study.data[access, arm, seeds[0]]
        rates = {n: study.rates(study.several(access, arm, seeds, n), n) for n in (0, *CHANGES)}
        for n, found in rates.items():
            row = name | {"changes": n or "0, not trained"} | {k: cell(summary(study.main, found[k])) if k in found else None for k in SERIES_RATES}
            if n:
                row["both right, per seed"] = " / ".join(f"{v:.1f}" for v in summary(study.main, found["both right"])["per_seed"])
            if n == TRANSITIONS and "swapped.pred" in saved:
                row["both right with the memory of another document"] = mean(study.rates(study.answers(access, arm, seeds, "swapped"), n)["both right"])
            out["changes"].append(row)
            out["by_load"] += [name | {"changes": n, "N": N} | {k: float(Loads(study.loads, [N]).mean(v).mean() * 100) for k, v in found.items()}
                               for N in study.cfg["primary_loads"]]
        pred = study.several(access, arm, seeds, TRANSITIONS)
        right = study.right(pred, TRANSITIONS)
        for t in times:
            here = Loads(np.where(study.first == t, study.loads, 0), study.cfg["primary_loads"]) if t else None
            out["by_time"].append(name | {"changed at transition": t or "never", "right": cell(summary(study.main, right[..., t].astype(float))),
                                          "old value": mean(pred[..., t] == study.old[:, [t]]) if t else None,
                                          "right, if it is the only change": cell(summary(here, rates[1]["changed"])) if t else None})
        out["again"] += [name | {"changes": n} | {k: cell(summary(study.main, v)) for k, v in study.again(access, arm, seeds, n).items()} for n in CHANGES[1:]]
        versions = {n: study.versions(access, arm, seeds, n) for n in CHANGES[1:]}
        out["again_values"] += [name | {"changes": n} | {k: mean(found[k]) if k in found else None for k in VERSIONS} for n, found in versions.items()]
        out["wrong_answers"] += [name | {"changes": n} | {k: mean(v) for k, v in wrong_answers(study, study.several(access, arm, seeds, n), n).items()}
                                 for n in (1, TRANSITIONS)]
        for other in ("coconut", "residual"):
            if f"run_as_{other}.pred" in saved:
                found = {n: study.rates(study.several(access, arm, seeds, n, f"run_as_{other}"), n) for n in CHANGES}
                out["other_rules"].append(name | {"run with the rule of": SHORT[other]} | {f"both right, changes: {n}": mean(found[n]["both right"]) for n in CHANGES}
                                          | {f"{k}, changes: {TRANSITIONS}": mean(found[TRANSITIONS][k]) for k in ("kept", "changed", "old value")})
        for t in times if "shared_1.pred" in saved else ():
            pred = study.answers(access, arm, seeds, f"shared_{t}") if t else pred
            right, own, others = study.right(pred, TRANSITIONS), [t] if t else times[1:], [u for u in times[1:] if u != t]
            out["one_update"].append(name | {"mean update used": f"at transition {t}" if t else "nowhere, as trained", "its fact: new value": mean(right[..., own].mean(2)),
                                             "its fact: old value": mean((pred == study.old[:, None])[..., own].mean(2)),
                                             "other changed facts right": mean(right[..., others].mean(2)), "untouched fact right": mean(right[..., 0])})
    for access, a, b, seeds in study.matched():
        name = {"access": access, "difference": f"{SHORT[a]} − {SHORT[b]}"}
        first, second = ({n: study.rates(study.several(access, arm, seeds, n), n) for n in CHANGES} for arm in (a, b))
        for k in SERIES_RATES:
            out["contrasts"] += [name | {"rate": k, "changes": str(n)} | renamed(difference(study.main, first[n][k], second[n][k])) for n in CHANGES]
            gain = [rates[TRANSITIONS][k] - rates[1][k] for rates in (first, second)]
            out["contrasts"].append(name | {"rate": k, "changes": f"from 1 to {TRANSITIONS}"} | renamed(difference(study.main, *gain)))
        first, second = (study.right(study.several(access, arm, seeds, TRANSITIONS), TRANSITIONS).astype(float) for arm in (a, b))
        out["time_contrasts"] += [name | {"changed at transition": t or "never"} | renamed(difference(study.main, first[..., t], second[..., t])) for t in times]
        for n in CHANGES[1:]:
            first, second = (study.again(access, arm, seeds, n) for arm in (a, b))
            out["again_contrasts"] += [name | {"changes": n, "rate": k} | renamed(difference(study.main, first[k], second[k])) for k in list(first)[:4]]
    worlds = ((TRANSITIONS, "motion"), (1, "motion_one"))
    return out | {"document_part": [{"changes": n} | r for n, name in worlds for r in part_rows(study, name)],
                  "motion": [{"changes": n} | r for n, name in worlds for r in motion_rows(study, name)]}


def training_rows(study):
    """C and R after this training and after the first one, on the same seeds and documents, and how far the difference R - C has moved."""
    out, mean = {"C": [], "R": [], "R − C": []}, lambda x: float(study.main.mean(x).mean() * 100)
    seeds = [s for s in study.seeds(("state", C), ("state", R)) if s in study.before.seeds(("state", C), ("state", R))]
    for same, n in [(False, n) for n in CHANGES] + [(True, n) for n in CHANGES[1:]] if seeds else ():
        rates = lambda s, arm: s.again("state", arm, seeds, n) if same else s.rates(s.several("state", arm, seeds, n), n)
        now, then = ({arm: rates(s, arm) for arm in (C, R)} for s in (study, study.before))
        for k in ("last value" if same else "changed", "kept", "both right"):
            for label, scores in (("C", lambda s: s[C][k]), ("R", lambda s: s[R][k]), ("R − C", lambda s: s[R][k] - s[C][k])):
                out[label].append({"arm": label, "changes": n, "they hit": "one fact" if same else "different facts", "rate": k, "first training": mean(scores(then)),
                                   "this training": mean(scores(now))} | renamed(difference(study.main, scores(now), scores(then))))
    return [r for rows in out.values() for r in rows]


def removal_rows(study):
    """From recall.removal, for every arm of both trainings: does the value before the last one come back if the update knows a wrong one?"""
    out = []
    for training, s in (("first", study.before), ("this one", study)):
        for access, arm in s.cells:
            paths = [folder(s.cfg, access, arm, seed) / "eval" / f"removal_{s.split}.npz" for seed in s.cfg["seeds"]]
            found = [dict(np.load(p)) for p in paths if p.exists()]
            for w, n in enumerate((1, TRANSITIONS)) if found else ():
                pred, before = np.stack([f["pred"][:, w] for f in found], 1), found[0]["previous"][:, w]
                rate = {(k, u): (pred[..., u] == gold[:, None]).astype(float) for k, gold in (("last", found[0]["last"]), ("before", before)) for u in (0, 1)}
                back = renamed(difference(study.main, rate["before", 1], rate["before", 0]))
                out.append({"training": training, "arm": SHORT[arm], "seeds": len(found), "changes of the fact": n}
                           | {f"{'own update' if u == 0 else 'update of the twin'}: {k}": cell(summary(study.main, rate[key, u]))
                              for u in (0, 1) for k, key in (("last value", "last"), ("the one before it", "before"))}
                           | {"the one before it comes back, points": back["points"], "95% CI": back["95% CI"], "per seed": back["per seed"]})
    return out


def late_rows(study):
    """Changes to one fact by the transition of the last one, after both trainings. With five changes the last one always comes at the end."""
    out, seeds = [], [s for s in study.seeds(("state", C), ("state", R)) if s in study.before.seeds(("state", C), ("state", R))]
    for n in CHANGES[1:] if seeds else ():
        last = study.turns[:, :n].max(1)
        then, now = ({arm: s.again("state", arm, seeds, n) for arm in (C, R)} for s in (study.before, study))
        for t in np.unique(last).tolist():
            here = Loads(np.where(last == t, study.loads, 0), study.cfg["primary_loads"])
            for k in ("last value", "both right"):
                out.append({"changes": n, "last one at transition": t, "rate": k}
                           | {f"{SHORT[arm]}, {label}": float(here.mean(rates[arm][k]).mean() * 100) for arm in (C, R) for label, rates in (("first training", then), ("this one", now))}
                           | {"difference": "R − C, this training"} | renamed(difference(here, now[R][k], now[C][k])))
    return out


def strength_rows(study):
    """From recall.removal: which value R answers after five changes to one fact, if single updates in its sum are scaled."""
    out, turns = [], np.arange(TRANSITIONS)
    for training, s in (("first", study.before), ("this one", study)):
        paths = [folder(s.cfg, "state", R, seed) / "eval" / f"removal_{s.split}.npz" for seed in s.cfg["seeds"]]
        found = [dict(np.load(p)) for p in paths if p.exists()]
        values = np.concatenate([study.new[:, 1:], study.old[:, -1:]], 1)  # of the five changes in their order, then the one in the document
        for k, name in enumerate(SCALED) if found else ():
            told = np.stack([f["scaled"][:, k, 0] for f in found], 1)[..., None] == values[:, None]
            kept = np.stack([f["scaled"][:, k, 1] for f in found], 1) == study.old[:, :1]
            share = lambda x: float(study.main.mean(x.astype(float)).mean() * 100)
            sizes = np.mean([study.main.mean(f["sizes"]) for f in found], 0)
            out.append({"training": training, "arm": SHORT[R], "seeds": len(found), "sum of the updates": name} | {f"value of change {t + 1}": share(told[..., t]) for t in turns}
                       | {"value in the document": share(told[..., -1]), "none of these": share(~told.any(-1)), "untouched fact right": share(kept),
                          "size of updates 1 to 5, document part": " / ".join(f"{v:.1f}" for v in sizes) if k == 0 else None})
    return out


def wrong_answers(study, pred, n):
    """What is said about the untouched fact and about the changed one, as (documents, seeds) matrices that add up to one."""
    arrived, out = np.where(study.rank < n, study.new, -1)[:, None], {}
    values = np.stack([np.isin(p, r["values"]) for p, r in zip(pred, study.rows)])
    for label, fact, gold in (("untouched fact", 0 * study.first, study.old), ("changed fact", study.first, study.new)):
        asked, value = pick(pred, fact), pick(values, fact)
        right, old = (asked == pick(which, fact)[:, None] for which in (gold, study.old))
        news = (asked[..., None] == arrived).any(2) & ~right
        out |= {f"{label}: right": right} | ({f"{label}: its old value": old} if gold is study.new else {}) | {
            f"{label}: value of another change": news, f"{label}: another value of the document": value & ~old, f"{label}: anything else": ~(right | old | news | value)}
    return out


# ------------------------------------------------------------------------------------------------- task 4: SQuAD


class Text(Study):
    def __init__(self, name, split):
        super().__init__(name, split)
        if self.data:
            self.main = Articles([r["article"] for r in self.rows])
            self.short = np.array([r["answer_tokens"] <= 3 for r in self.rows])
            _, self.document = np.unique([r["document"] for r in self.rows], return_inverse=True)
        self.pairs = {}
        for key in self.data:
            path = folder(self.cfg, *key) / "eval" / "pairs.jsonl"
            if split == "test" and path.exists():
                self.pairs[key] = read_rows(path)

    def scores(self, access, arm, seeds, K, key="em"):
        """(questions, seeds)."""
        out = []
        for s in seeds:
            rows = self.data[access, arm, s]
            b = rows[0]["budgets"].index(K) if K in rows[0]["budgets"] and len(rows[0][key]) > 1 else 0
            out.append([float(r[key][b]) for r in rows])
        return np.array(out).T


def several(study):
    """Documents with at least two questions whose first references differ, as lists of question indices."""
    groups = {}
    for i, d in enumerate(study.document):
        groups.setdefault(d, []).append(i)
    return [g for g in groups.values() if len({study.rows[i]["answer"].lower() for i in g}) == len(g) > 1]


def text_tables(study):
    K0, budgets, out = study.cfg["primary_budget"], study.cfg["budgets"], {k: [] for k in ("scores", "contrasts", "pairs", "pair_contrasts", "several_questions")}
    shared = several(study)
    for access, arm in study.cells:
        seeds = study.seeds((access, arm))
        if not seeds:
            continue
        name, get = {"access": access, "arm": SHORT[arm], "seeds": len(seeds)}, lambda K, key="em": study.scores(access, arm, seeds, K, key)
        steps = budgets if arm not in ("direct", "question_only", "identity") else [K0]
        top, soft = summary(study.main, get(K0)), summary(study.main, get(K0, "f1"))
        row = name | {f"EM at K={K}": float(get(K).mean() * 100) if K in steps else None for K in budgets}
        row |= {"95% CI": f"[{top['low']:.1f}, {top['high']:.1f}]", "per seed": " / ".join(f"{v:.1f}" for v in top["per_seed"]), f"F1 at K={K0}": cell(soft),
                "EM, answers of 1-3 tokens": float(get(K0)[study.short].mean() * 100), "EM, longer answers": float(get(K0)[~study.short].mean() * 100)}
        for key, label in (("as_coconut_em", "EM, run with the rule of C"), ("as_residual_em", "EM, run with the rule of R"),
                           ("swapped_em", "EM with the memory of another document"), ("slots_only_em", "EM, same writer, reader sees the slots only")):
            row[label] = float(get(K0, key).mean() * 100) if key in study.data[access, arm, seeds[0]][0] else None
        out["scores"].append(row)
        em = get(K0)
        out["several_questions"].append(name | {"documents": len(shared), "questions": sum(map(len, shared)), "EM": float(100 * np.mean([em[g].mean(0) for g in shared])),
                                                "all questions of a document right": float(100 * np.mean([em[g].min(0) for g in shared]))})
        if all((access, arm, s) in study.pairs for s in seeds):
            found = pair_scores(study, access, arm, seeds, K0)
            group = Articles([r["article"] for r in study.pairs[access, arm, seeds[0]]])
            out["pairs"].append(name | {"pairs": len(group.index)} | {label: cell(summary(group, v)) for label, v in found.items()})
    for access, a, b, seeds in study.matched():
        name = {"access": access, "difference": f"{SHORT[a]} − {SHORT[b]}"}
        for key in ("em", "f1"):
            for K in budgets:
                found = renamed(difference(study.main, study.scores(access, a, seeds, K, key), study.scores(access, b, seeds, K, key)))
                out["contrasts"].append(name | {"score": key.upper(), "K": K} | {n.replace("documents", "questions"): v for n, v in found.items()})
        if all((access, arm, s) in study.pairs for arm in (a, b) for s in seeds):
            first, second = (pair_scores(study, access, arm, seeds, K0) for arm in (a, b))
            group = Articles([r["article"] for r in study.pairs[access, a, seeds[0]]])
            out["pair_contrasts"] += [name | {"rate": k} | {n.replace("documents", "pairs"): v for n, v in renamed(difference(group, first[k], second[k])).items()}
                                      for k in first]
    return out


def pair_scores(study, access, arm, seeds, K):
    out = {}
    for s in seeds:
        rows = study.pairs[access, arm, s]
        b = rows[0]["budgets"].index(K) if K in rows[0]["budgets"] else 0
        one, two = (np.array([r[w]["em"][b] for r in rows]) for w in ("original", "edited"))
        for label, v in (("EM, original evidence", one), ("EM, edited evidence", two), ("both right", one * two),
                         ("original answer under edited evidence", np.array([r["old_under_edit"][b] for r in rows]))):
            out.setdefault(label, []).append(v)
    return {k: np.stack(v, 1) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------- predictions


def write_predictions(study, path):
    """One line per question at the primary budget, with one prediction column for every run."""
    keys = sorted(study.data, key=lambda k: (study.cells.index(k[:2]), k[2]))
    columns = ["/".join(map(str, k)) for k in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as raw:  # the same content always gives the same file
        lines = []
        if isinstance(study, Text):
            lines.append(["id", "article", "answer_tokens", *columns])
            at = [study.data[k][0]["budgets"].index(study.cfg["primary_budget"]) for k in keys]
            for i, r in enumerate(study.rows):
                lines.append([r["id"], r["article"], r["answer_tokens"], *(study.data[k][i]["text"][b] for k, b in zip(keys, at))])
        elif isinstance(study, Series):
            lines.append(["document", "load", "world", "changes", "changed_at", "key", "old_value", "current_value", *columns])
            for i, r in enumerate(study.rows):  # one change, a change at every transition, and five changes to the fact of the last one
                for world, n, at, facts in (("several", 1, 1, [0, r["turns"][0]]), ("several", TRANSITIONS, -1, range(1 + TRANSITIONS)), ("again", TRANSITIONS, -1, [0, TRANSITIONS])):
                    for t in facts:
                        place, new = (r["changed"][t - 1], r["new"][t - 1]) if t else (r["a"], r["values"][r["a"]])
                        lines.append([r["id"], r["load"], world, n, t or "never", r["keys"][place], r["values"][place], new,
                                      *(int(study.data[k][f"{world}.pred"][i, at, t]) for k in keys)])
        elif isinstance(study, Static):
            lines.append(["document", "load", "query", "position", "key", "answer", *columns])
            at = [study.budgets(k).index(study.cfg["primary_budget"]) for k in keys]
            for i, r in enumerate(study.rows):
                for q, place in enumerate(r["queries"]):
                    lines.append([r["id"], r["load"], q, place, r["keys"][place], r["values"][place], *(int(study.data[k]["uncued.pred"][i, q, b]) for k, b in zip(keys, at))])
        else:
            lines.append(["document", "load", "world", "event_before_slot", "asked", "key", "old_value", "event_value", *columns])
            for i, r in enumerate(study.rows):
                for w, world in enumerate(WORLDS):
                    for role, which in enumerate(("a", "b")):
                        old = r["twin"] if world == "twin" and which == "a" else r["values"][r[which]]
                        event = r["values"][r["b"]] if world == "reaffirm" else r["new"]
                        step = EVENT_STEPS.index(study.cfg["primary_step"])
                        lines.append([r["id"], r["load"], world, study.cfg["primary_step"], "AB"[role], r["keys"][r[which]], old, event,
                                      *(int(study.data[k]["worlds.pred"][i, w, step, role]) for k in keys)])
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows(lines)
        raw.write(text.getvalue().encode())


# -------------------------------------------------------------------------------------------------------- figures


def styles():
    from analyze import BLUE, INK, MUTED, ORANGE
    from analyze_step_decay import STYLE

    more = {"identity": dict(color="#a05cc8", marker="P", linestyle=(0, (4, 2))), "direct": dict(color=MUTED, marker="*", linestyle=(0, (1, 2))),
            "rmt": dict(color="#8a6d3b", marker="X", linestyle=(0, (4, 2))), "gist": dict(color="#c0407a", marker="p", linestyle=(0, (4, 2))),
            "question_only": dict(color="#b0b0b0", marker=".", linestyle=(0, (1, 2)))}
    assert {STYLE[C]["color"], STYLE[R]["color"]} == {BLUE, ORANGE} and INK
    return STYLE | more


def draw(ax, xs, means, lows, highs, arm, look):
    from analyze_step_decay import LINE

    ax.plot(xs, means, label=SHORT[arm], **LINE | look[arm])
    ax.vlines(xs, lows, highs, color=look[arm]["color"], linewidth=1, alpha=0.6)


def static_figure(study, tables, path):
    """Recall against load, against the number of slots, and by access condition."""
    from analyze import MUTED
    from analyze_step_decay import new_axes

    look, K0, budgets = styles(), study.cfg["primary_budget"], study.cfg["budgets"]
    fig, axes = new_axes(3, (12.5, 4.1))
    strict = [arm for access, arm in study.cells if access == "state" and study.seeds((access, arm))]
    loads = sorted({r["N"] for r in tables["by_load"]})
    for shift, arm in enumerate(strict):
        rows = [r for r in tables["by_load"] if (r["access"], r["arm"]) == ("state", SHORT[arm]) and r["K"] in (K0, "any")]
        x = [i + 0.05 * (shift - len(strict) / 2) for i in range(len(loads))]
        draw(axes[0], x, *([r[k] for r in rows] for k in ("recall", "low", "high")), arm, look)
        if arm != "identity":
            found = [summary(study.main, study.scores("state", arm, study.seeds(("state", arm)), K)) for K in budgets]
            draw(axes[1], [K + 0.06 * (shift - len(strict) / 2) for K in budgets], *([f[k] for f in found] for k in ("mean", "low", "high")), arm, look)
        else:
            level = tables["recall"][[(r["access"], r["arm"]) for r in tables["recall"]].index(("state", "Identity"))][f"K={K0}"]
            axes[1].axhline(level, color=look[arm]["color"], linewidth=1.5, linestyle=look[arm]["linestyle"])
    axes[0].plot(range(len(loads)), [100 / n for n in loads], color=MUTED, linewidth=1, linestyle=(0, (1, 3)))
    axes[0].annotate("one record kept", (1, 100 / loads[1]), xytext=(-6, -4), textcoords="offset points", ha="right", fontsize=7.5, color=MUTED)
    axes[0].set(title=f"One-vector memory, K={K0}", xticks=range(len(loads)), xticklabels=loads, xlabel="Records in the document (N)", ylabel="Recall, %", ylim=(0, 103))
    axes[1].set(title=f"The same by slots, mean over N={', '.join(map(str, study.cfg['primary_loads']))}", xticks=budgets, xlabel="Slots before the query (K)")
    order, labels = [a for a in ("state", "slot_kv", "vectors", "full") if any(study.seeds(c) for c in study.cells if c[0] == a)], []
    place = 0
    for access in order:
        arms = [arm for a, arm in study.cells if a == access and arm != "question_only" and study.seeds((a, arm))]
        for i, arm in enumerate(arms):
            f = summary(study.main, study.scores(access, arm, study.seeds((access, arm)), K0))
            axes[2].errorbar(place + i, f["mean"], yerr=[[max(0, f["mean"] - f["low"])], [max(0, f["high"] - f["mean"])]], color=look[arm]["color"],
                             marker=look[arm]["marker"], markersize=7, linewidth=1.2)
            axes[2].annotate(f"{f['mean']:.0f}", (place + i, f["mean"]), xytext=(0, -7), textcoords="offset points", ha="center", va="top", fontsize=7.5)
        labels.append((place + (len(arms) - 1) / 2, access))
        place += len(arms) + 1
    axes[2].set(title=f"By access condition, K={K0}", xticks=[x for x, _ in labels], xticklabels=[name for _, name in labels], ylim=(0, 106))
    finish(fig, axes, look, [arm for arm in look if any(arm == b and arm != "question_only" and study.seeds((a, b)) for a, b in study.cells)], path)


def finish(fig, axes, look, arms, path, more=()):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], label=SHORT[a], linewidth=2, markersize=6, **look[a]) for a in arms] + [*more]
    fig.legend(handles=handles, loc="outside lower center", ncols=min(10, len(handles)), frameon=False, fontsize=8.5)
    fig.savefig(path, dpi=170)


def edit_figure(study, tables, path):
    """Keeping the untouched fact against taking in the new one. The number at each point is the rate of getting both right."""
    from analyze_step_decay import new_axes

    look, t0 = styles(), study.cfg["primary_step"]
    order = [a for a in ("state", "slot_kv", "full") if any(study.seeds(c) for c in study.cells if c[0] == a)]
    fig, axes = new_axes(len(order), (4.3 * len(order), 4.4), sharex=True, sharey=True)
    for ax, access in zip(axes, order):
        points, taken = [], []
        for a, arm in study.cells:
            if a == access and study.seeds((a, arm)):
                rates = study.rates(study.predictions(a, arm, study.seeds((a, arm)), "worlds", "target", t0))
                points.append((arm, *(summary(study.main, rates[k]) for k in ("keep", "update", "joint"))))
        for arm, x, y, joint in sorted(points, key=lambda p: p[1]["mean"]):
            at = x["mean"], y["mean"]
            ax.errorbar(*at, xerr=[[at[0] - x["low"]], [x["high"] - at[0]]], yerr=[[at[1] - y["low"]], [y["high"] - at[1]]],
                        color=look[arm]["color"], marker=look[arm]["marker"], markersize=8, linewidth=1.2)
            near = {side for a, b, side in taken if abs(at[0] - a) < 7 and abs(at[1] - b) < 7}
            side = min(set(range(4)) - near, default=0)  # above, below, right or left: the first one that no point close by uses
            offset, ha, va = [((0, 8), "center", "bottom"), ((0, -8), "center", "top"), ((9, 0), "left", "center"), ((-9, 0), "right", "center")][side]
            ax.annotate(f"{joint['mean']:.0f}", at, xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=8.5)
            taken.append((*at, side))
        ax.set(title=f"{access} (number: both facts right, %)", xlabel="Untouched fact still right, %", xlim=(-4, 106), ylim=(-4, 110))
    axes[0].set_ylabel("Edited fact answered with the new value, %")
    finish(fig, axes, look, [arm for arm in look if any(arm == b and study.seeds((a, b)) for a, b in study.cells)], path)


def series_figure(study, tables, path):
    """One-vector access. Above: three rates by the number of changes. Below: right answers by the time of the change if every transition brings
    one, and the last value of a fact that changes again and again, beside the same last change after changes to other facts."""
    from matplotlib.lines import Line2D

    from analyze import MUTED
    from analyze_step_decay import new_axes

    look, arms = styles(), {arm: study.seeds(("state", arm)) for access, arm in study.cells if access == "state" and study.seeds((access, arm))}
    fig, axes = new_axes(6, (13.5, 7.4), rows=2)
    earlier, faint = study.before if study.before and study.before.data else None, dict(alpha=0.4, linewidth=1.3)
    for ax, (xs, title, label, scores), first in zip(axes, series_panels(study, arms), series_panels(earlier, arms) if earlier else [None] * 6):
        for shift, arm in enumerate(arms):
            place = [x + 0.06 * (shift - len(arms) / 2) for x in xs]
            if first and earlier.seeds(("state", arm)):
                ax.plot(place, [summary(study.main, first[3](arm, x))["mean"] for x in xs], color=look[arm]["color"], linestyle=(0, (4, 2)), **faint)
            found = [summary(study.main, scores(arm, x)) for x in xs]
            draw(ax, place, *([f[k] for f in found] for k in ("mean", "low", "high")), arm, look)
        ax.set(title=title, xticks=xs, xlabel=label, ylim=(0, 100))
    axes[3].set_xticks(range(1 + TRANSITIONS), ["never", *range(1, 1 + TRANSITIONS)])
    more = [Line2D([], [], label=f"the same arm after the first training ({FIRST_TRAINING[study.name]})", color=MUTED, linestyle=(0, (4, 2)), **faint)] if earlier else []
    finish(fig, axes, look, [arm for arm in look if arm in arms], path, more)


def series_panels(study, arms):
    """(x values, title, x label, scores of an arm at x as a matrix of documents and seeds) for the six panels."""
    seeds, each = lambda arm: study.seeds(("state", arm)), "Changes, each to another fact"
    rate = lambda k: lambda arm, n: study.rates(study.several("state", arm, seeds(arm), n), n)[k]
    again = lambda k: lambda arm, n: study.again("state", arm, seeds(arm), n)[k]
    five = lambda arm, t: study.right(study.several("state", arm, seeds(arm), TRANSITIONS), TRANSITIONS)[..., t].astype(float)
    return ((CHANGES, "Both facts right, %", each, rate("both right")), (CHANGES, "Untouched fact right, %", each, rate("kept")),
            (CHANGES, "Changed fact right, %", each, rate("changed")),
            (range(1 + TRANSITIONS), "Five changes: right by the time of the change, %", "Transition of the change", five),
            (CHANGES[1:], "One fact changed every time: last value right, %", "Changes, all to the same fact", again("last value")),
            (CHANGES[1:], "The same last change, earlier ones on other facts, %", each, again("last value, earlier changes on other facts")))


def text_figure(study, tables, path):
    """Exact match by slots under every access condition that has slots, and the paired difference to C under state access."""
    from analyze import MUTED
    from analyze_step_decay import new_axes

    look, budgets, K0 = styles(), study.cfg["budgets"], study.cfg["primary_budget"]
    shown = [a for a in ("state", "full") if any(study.seeds((a, arm)) for arm in CARRY_ARMS)]
    fig, axes = new_axes(len(shown) + 1, (4.6 * (len(shown) + 1), 4.1))
    level = lambda access, arm: float(study.scores(access, arm, study.seeds((access, arm)), K0).mean() * 100)
    for ax, access in zip(axes, shown):
        arms = [arm for a, arm in study.cells if a == access and study.seeds((a, arm)) and arm in (*CARRY_ARMS, "identity", "direct")]
        for shift, arm in enumerate(arms):
            if arm not in CARRY_ARMS:
                ax.axhline(level(access, arm), color=look[arm]["color"], linewidth=1.5, linestyle=look[arm]["linestyle"])
                ax.annotate(SHORT[arm], (budgets[-1], level(access, arm)), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8)
                continue
            found = [summary(study.main, study.scores(access, arm, study.seeds((access, arm)), K)) for K in budgets]
            draw(ax, [K + 0.06 * (shift - len(arms) / 2) for K in budgets], *([f[k] for f in found] for k in ("mean", "low", "high")), arm, look)
        ax.set(title=f"{access}: exact match, %", xticks=budgets, xlabel="Slots before the question (K)")
        ax.set_ylim(0, None)
    anchors = [f"{SHORT[a]} ({what}) {level('full', a):.0f}%" for a, what in (("direct", "sees the text"), ("question_only", "no text")) if study.seeds(("full", a))]
    if anchors and shown == ["state"]:
        axes[0].annotate("Not drawn: " + ", ".join(anchors), (0.02, 0.03), xycoords="axes fraction", fontsize=8, color=MUTED)
    axes[-1].axhline(0, color=MUTED, linewidth=1)
    for shift, arm in enumerate((R, DECAY, "identity")):
        rows = [r for r in tables["contrasts"] if (r["access"], r["difference"], r["score"]) == ("state", f"{SHORT[arm]} − {SHORT[C]}", "EM")]
        if rows:
            draw(axes[-1], [int(r["K"]) + 0.06 * (shift - 1) for r in rows], *([r[k] for r in rows] for k in ("points", "low", "high")), arm, look)
    axes[-1].set(title="state: difference to C, points", xticks=budgets, xlabel="Slots before the question (K)")
    finish(fig, axes, look, [arm for arm in look if arm in (*CARRY_ARMS, "identity") and any(b == arm and study.seeds((a, b)) for a, b in study.cells)], path)


def overview_figure(split):
    """The four results of the summary under state access: recall by slots, both facts right after an edit, SQuAD by slots, and what each
    transition of the edit task leaves of the first state."""
    from analyze import MUTED
    from analyze_step_decay import LINE, new_axes

    look, order = styles(), (C, FIRST, DECAY, R, "identity")
    static, edits, text = Static("static", split), Edits("edits", split), Text("short_squad", split)
    if not (static.data and edits.data and text.data):
        print(f"overview, {split}: static, edits and short_squad are needed")
        return
    fig, axes = new_axes(4, (10, 7.4), rows=2)
    for ax, study, title in ((axes[0], static, "Delayed recall: right answers, %"), (axes[2], text, "Question about a SQuAD sentence: exact match, %")):
        budgets, arms = study.cfg["budgets"], [a for a in order if study.seeds(("state", a))]
        for shift, arm in enumerate(arms):
            seeds = study.seeds(("state", arm))
            if arm == "identity":
                level = float(study.main.mean(study.scores("state", arm, seeds, budgets[-1])).mean() * 100)
                ax.axhline(level, color=look[arm]["color"], linewidth=1.5, linestyle=look[arm]["linestyle"])
                continue
            found = [summary(study.main, study.scores("state", arm, seeds, K)) for K in budgets]
            draw(ax, [K + 0.07 * (shift - len(arms) / 2) for K in budgets], *([f[k] for f in found] for k in ("mean", "low", "high")), arm, look)
        ax.set(title=title, xticks=budgets, xlabel="Slots before the question")
        ax.set_ylim(0, None)
    arms = [a for a in order if edits.seeds(("state", a))]
    for place, arm in enumerate(reversed(arms)):
        found = {k: summary(edits.main, v) for k, v in edits.rates(edits.predictions("state", arm, edits.seeds(("state", arm)), "worlds", "target", edits.cfg["primary_step"])).items()}
        both = found["joint"]
        axes[1].barh(place, both["mean"], height=0.55, color=look[arm]["color"])
        axes[1].errorbar(both["mean"], place, xerr=[[both["mean"] - both["low"]], [both["high"] - both["mean"]]], color=MUTED, linewidth=1)
        axes[1].annotate(f"{both['mean']:.0f}   (kept {found['keep']['mean']:.0f}, changed {found['update']['mean']:.0f})", (both["high"], place), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8.5)
    axes[1].set(title="One fact changed, another kept: both right, %", yticks=range(len(arms)), yticklabels=[SHORT[a] for a in reversed(arms)], xlim=(0, 100))
    axes[1].grid(False)
    for arm in (a for a in arms if a in CARRY_ARMS):
        cosine = np.median(movement(edits, "state", arm)[..., 5], 0)
        axes[3].plot(range(1, len(cosine) + 1), cosine, **LINE | look[arm])
    axes[3].axvline(edits.cfg["primary_step"] + 0.5, color=MUTED, linewidth=1, linestyle=(0, (1, 3)))
    axes[3].annotate("the fact changes", (edits.cfg["primary_step"] + 0.5, 0.03), xytext=(5, 0), textcoords="offset points", fontsize=8.5, color=MUTED)
    axes[3].set(title="Edit task: likeness of the stored content to slot 1 (cosine)", xlabel="Slot", ylim=(0, 1.03))
    path = report_dir(static.cfg, split).parent.parent / "overview.png"
    finish(fig, axes, look, [a for a in order if any(s.seeds(("state", a)) for s in (static, edits, text))], path)
    print(path)


# --------------------------------------------------------------------------------------------------------- report

TITLES = {"static": "Delayed key-value recall", "static_k2": "Delayed key-value recall, trained with two slots only",
          "static_k6": "Delayed key-value recall, trained with six slots only", "static_long": "Delayed key-value recall, nine epochs",
          "static_own": "Delayed key-value recall, every arm with its own warm-up", "static_pretrained": "Delayed key-value recall without the shared start (pilot)", "edits": "One fact edited, another one kept", "series": "Several facts changed in a row", "series_again": "Several facts changed in a row, trained with more changes to one fact", "short_squad": "Short SQuAD",
          "short_squad_d2": "Short SQuAD with two distractor sentences", "squad_paragraph": "SQuAD paragraphs"}
NOTES = {  # table: (heading, how to read it)
    "recall": ("Recall by arm", "Percent of questions answered with the right token, no cue. Mean over the loads {loads}, up to four questions per document, every "
               "document counted once. K is the number of slots before the question. One model per arm and seed serves all budgets."),
    "contrasts": ("Paired differences", ""),
    "by_load": ("Every load", "CSV only."),
    "cues": ("Cues, K={K}", "The target question alone. A cue names a key before the records and never its value. A wrong cue names another key."),
    "content": ("Does the answer follow the memory? K={K}", "The edited world is the same document with one value replaced. The last two columns compare the memory of another "
                "document of the same load with the intact one."),
    "positions": ("Place of the asked record", "CSV only."),
    "readout": ("One writer, two readouts, K={K}", "A test-time intervention on the arms trained with full access: the reader keeps its positions and loses everything but the slots."),
    "other_rules": ("Weights of one rule run with another", "The trained weights stay, only the carry changes at test time."),
    "shared_updates": ("Which updates know about the document?", "A test-time intervention. The update is what a transition adds to the part of the state that its rule carries over. "
                       "Here it is replaced by its mean over the documents of the batch, which says nothing about a single one. Target question alone in delayed recall."),
    "document_part": ("What do the transitions do to the part of the state that is special to the document?", "That part is the difference from the mean over the batch. "
                      "The cosine compares it with the one in slot 1. The size of the update is relative to the part that is already in the state: near 0 it leaves the memory alone. "
                      "For C the update is the whole next state. Medians over documents, K={K}."),
    "start": ("The shared start, before any transition is trained", "All arms begin with these weights. The target question alone, mean over the loads {loads}."),
    "own_start": ("The own start of each arm", "After a warm-up with its own rule and all slot budgets, before the main training. The target question alone, mean over the loads {loads}."),
    "motion": ("Movement of the state", "CSV only."),
    "rates": ("Rates after the edit", "Event before slot {step}, K={K}, mean over the loads {loads}. Keep: the untouched fact is right. Update: the edited fact has its new value. "
              "Stale: it still has the old one. Joint: both facts are right."),
    "by_step_and_load": ("Every load and event time", "CSV only."),
    "errors": ("What the wrong answers are", "Percent of all answers."),
    "controls": ("Control worlds", "Worlds of the same length. The question never says whether its key was edited."),
    "forced": ("The carry changed at test time", "Same weights. The coefficient is forced to 0 (as C) or 1 (as R) at the event alone, where the state before it stays the same, or to 1 at all "
               "steps without an event. Everything after a changed transition is recomputed."),
    "changes": ("Rates by the number of changes", "Always {K} slots, so five transitions. Every change hits a fact of its own at a transition of its own, and with five changes no transition is "
                "quiet. Mean over the loads {loads}. Kept: a fact that never changes is right. Changed: one changed fact has its new value. These two facts and this change are the same in every "
                "row. Old value: the changed fact is answered as before. All facts: the share of the whole document that is right."),
    "by_time": ("Five changes: right answers by the time of the change", "What changed at transition 5 has passed through no further transition, what changed at transition 1 through four, and "
                "what never changed through all five. Last column: the same change alone, on the documents where it is the one that every world has."),
    "time_contrasts": ("Differences by the time of the change, five changes", ""),
    "again": ("One fact changed again and again", "All changes hit the same fact. Earlier value: any that it had before. Last column: the same last change, but the earlier ones hit other facts."),
    "again_contrasts": ("Differences if one fact changes again and again", ""),
    "again_values": ("One fact changed again and again: which of its values is the answer?", "Percent of all answers."),
    "trainings": ("This training against the first one", "The same arms, seeds and documents after the training of [`series`](../../series/{split}/report.md), where 19% of the documents changed one "
                  "fact again and again and 2% of the questions asked for such a fact. Here it is 50% and 12.5%. Points: this training minus the first one. In the rows `R − C` they "
                  "show how far the difference between the arms has moved."),
    "late": ("One fact changed again and again, by the transition of the last change", "The last value, and with it the untouched fact, for the arms of both trainings. With five changes the "
             "last one always comes at transition 5. With two or three it can come earlier, and then quiet transitions follow."),
    "strength": ("Does the loudest update win?", "A test-time intervention from `recall.removal`. In R the final state is the first one plus all updates. After five changes to one fact, single updates "
                 "are scaled in this sum. Percent of all answers about the changed fact, and beside them the untouched one. The size is the root mean square of what an update has special to the document. "
                 "1.45 is the ratio of the last sizes after the two trainings, measured on validation documents at seeds 17 and 29, and 0.69 its inverse."),
    "removal": ("Does an update remove the value that it replaces?", "A test-time intervention from `recall.removal`, for the arms of both trainings. The last event changes the asked fact, "
                "for the first time or after four other changes of it. The update of this transition then comes from a twin document in which the fact had another value right before. "
                "An update that removes the old value now removes a wrong one, and the real one comes back. If the update only adds the new value, nothing changes."),
    "wrong_answers": ("What the wrong answers are", "Percent of all answers."),
    "one_update": ("One update that knows nothing about the document", "A test-time intervention with five changes. The update of one transition is replaced by its mean over the documents of the "
                   "batch. If an update writes only its own change, only that fact is lost and its old value comes back."),
    "scores": ("Scores by arm", "Exact match after SQuAD normalization, best over the references. K is the number of slots before the question. `Run with the rule "
               "of` keeps the trained weights and changes only the carry at test time."),
    "pairs": ("The same question under original and edited evidence, K={K}", ""),
    "pair_contrasts": ("Differences on the pairs", ""),
    "several_questions": ("Documents with several questions, K={K}", "All questions are read from one memory, and their answers differ."),
    "costs": ("Cost of one document, K={K}", "Median over single documents on an otherwise idle GPU. Memory is what the reader receives."),
    "runs": ("Runs", "")}
CSV_ONLY = ("by_load", "positions", "motion", "by_step_and_load")
HIDDEN = ("low", "high")


def cost_rows(study):
    out = []
    for access, arm in study.cells:
        for seed in study.cfg["seeds"]:
            path = folder(study.cfg, access, arm, seed) / "eval" / "cost.json"
            if path.exists():
                out.append({"access": access, "arm": SHORT[arm], "seed": seed} | json.loads(path.read_text()))
                break
    return out


def report(study, tables, figure):
    out, cfg = report_dir(study.cfg, study.split), study.cfg
    out.mkdir(parents=True, exist_ok=True)
    tables = tables | {"costs": cost_rows(study), "runs": study.run_table()}
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    write_predictions(study, out / "predictions.csv.gz")
    figure(study, tables, out / "figure.png")
    words = {"loads": ", ".join(map(str, cfg.get("primary_loads", []))), "K": cfg["primary_budget"], "step": cfg.get("primary_step"), "split": study.split}
    done = [r for r in tables["runs"] if r["status"] == "done"]
    lines = [f"# {TITLES[study.name]}: {'validation' if study.split == 'val' else 'test'} set", "",
             f"{len(done)} of {len(tables['runs'])} planned runs are scored, on {len(study.rows):,} {'questions' if isinstance(study, Text) else 'documents'}. "
             f"Built by `python -m recall.analyze --study {study.name} --split {study.split}` from saved predictions. "
             "Intervals are 95% bootstrap intervals over " + ("articles." if isinstance(study, Text) else "documents within each load.")
             + " They do not include the spread between seeds, which is listed separately.", "", "![figure](figure.png)", ""]
    for name, rows in tables.items():
        if rows and name not in CSV_ONLY:
            heading, note = NOTES[name]
            columns = [c for c in dict.fromkeys(k for r in rows for k in r) if c not in HIDDEN]
            lines += [f"## {heading.format(**words)}", ""] + ([note.format(**words), ""] if note else []) + [table(rows, columns)]
    also = [f"[{name}.csv]({name}.csv)" for name in CSV_ONLY if tables.get(name)] + ["[predictions.csv.gz](predictions.csv.gz)"]
    lines += [f"Further files: {', '.join(also)}. Every table above is also a CSV file.", ""]
    (out / "report.md").write_text("\n".join(lines))
    print(out / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", nargs="+", choices=STUDIES, default=STUDIES)
    parser.add_argument("--split", nargs="+", choices=["val", "test"], default=["val", "test"])
    parser.add_argument("--overview", action="store_true", help="draw only the figure of the summary, from the first split")
    args = parser.parse_args()
    if args.overview:
        overview_figure(args.split[0])
        return
    parts = {"static": (Static, static_tables, static_figure), "edits": (Edits, edit_tables, edit_figure), "series": (Series, series_tables, series_figure)}
    for name in args.study:
        for split in args.split:
            task = load(ROOT / "configs" / f"recall_{name}.yaml")["task"]
            kind, tables, figure = parts.get(task, (Text, text_tables, text_figure))
            study = kind(name, split)
            if not study.data:
                print(f"{name}, {split}: no predictions yet")
                continue
            report(study, tables(study), figure)


if __name__ == "__main__":
    main()
