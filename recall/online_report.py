"""Report of the online study from saved predictions: two dialogue benchmarks and the paired edits of the Series. Needs no GPU and no weights.

    python -m recall.online_report --split val        # the two development sets
    python -m recall.online_report                    # the test sets and the new documents of the Series
    python -m recall.online_report --epochs 6         # the same for the longer training, in results/recall/online_memory/six_epochs/

Writes results/recall/online_memory/<split>/: report.md, every number in scores.csv and differences.csv, the development scores by epoch in curves.csv,
a figure, and the predictions of all runs with their IDs. Differences are Residual Coconut minus another arm. Intervals come from 10,000 bootstrap draws of whole dialogues, or of documents
within each load, with all arms, seeds and conditions together. Runs that do not exist are listed as missing.
"""

import argparse
import json
import lzma
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from analyze import table, write_csv
from config import RESULTS, ROOT, read_rows
from recall.analyze import Loads, resampled, summary
from recall.data import SERIES_LOADS, load_rows
from recall.dialogue import MULTIWOZ, SGD, clean, frame_changes, load_fields, score_frame
from recall.model import REFERENCES
from recall.runs import folder, load

C, R, RMT, GATED, FIXED = "coconut", "residual", "online_rmt", "gated_blend", "fixed_blend"
OTHERS = (C, RMT, GATED, FIXED)
ARMS = (R, *OTHERS)
LAST, WHOLE = REFERENCES  # shown beside the arms and outside the decision rule
LENGTHS = (3, 6)  # epochs of the two trainings of the study
LOOK = {C: dict(color="#2f86e8", marker="o"), R: dict(color="#ee6a2c", marker="s"), RMT: dict(color="#067a5b", marker="^"),  # any two can be told apart
        GATED: dict(color="#8c2f8f", marker="D"), FIXED: dict(color="#d6a800", marker="v", linestyle=(0, (4, 2)))}
SHORT = {R: "R", C: "C", RMT: "RMT-1", GATED: "Gated blend", FIXED: "Fixed blend", LAST: "Last exchange", WHOLE: "Whole dialogue"}
LONG = SHORT | {R: "**Residual Coconut (R)**", C: "Coconut (C)", RMT: "Online RMT-1", LAST: "*Reference: last exchange only*", WHOLE: "*Reference: whole dialogue, read again*"}
TITLE = {MULTIWOZ: "MultiWOZ 2.4", SGD: "SGD", "series": "Series"}
UNIT = {MULTIWOZ: "user turns", SGD: "user frames", "series": "documents"}
KINDS = ("kept", "new", "changed", "again")
ANSWERS = ("the right value", "an earlier value", "nothing", "something else")
TURNS = ((1, 1), (2, 3), (4, 6), (7, 10), (11, 99))
AGES = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 99))


def label(low, high):
    return str(low) if low == high else f"{low}+" if high == 99 else f"{low}-{high}"


def config_of(task, epochs=3, arm=None):
    """The config of a task at one training length. With three epochs, C and R of the Series are the runs of the earlier study."""
    if task == "series" and epochs == 3 and arm not in (C, R):
        task = "series_online"
    return ROOT / "configs" / f"recall_{task}{'' if epochs == 3 else f'_{epochs}ep'}.yaml"


def trained(task, epochs=3):
    """The arms, and with the longer training the two references of the dialogue sets."""
    return ARMS if epochs == 3 or task == "series" else ARMS + REFERENCES


def report_folder(epochs=3):
    folder = RESULTS / "recall" / "online_memory"
    return folder if epochs == 3 else folder / "six_epochs"


# ------------------------------------------------------------------------------------------------------ dialogues


class Dialogues:
    """Frames or single fields grouped by dialogue, all of them or a subset. Whole dialogues are resampled, with the same draws for every subset."""

    def __init__(self, dialogue, count, chosen=None):
        self.dialogue, self.count = dialogue, count
        self.units = np.arange(len(dialogue)) if chosen is None else np.flatnonzero(chosen)

    def mean(self, values):
        return values[self.units].mean(0)

    def interval(self, values):
        rows = self.dialogue[self.units]
        totals = np.stack([np.bincount(rows, column, self.count) for column in values[self.units].T], 1)
        weights = resampled(self.count, 0)
        with np.errstate(invalid="ignore"):  # a draw without any unit of a tiny subset
            return np.nanpercentile(weights @ totals / (weights @ np.bincount(rows, minlength=self.count))[:, None], [2.5, 97.5], axis=0)

    def size(self):
        return {"units": len(self.units), "dialogues": len(np.unique(self.dialogue[self.units]))}


@lru_cache(maxsize=None)
def field_score(task, categorical, accepted, answer):
    """The score of one filled field, from the scorer of the benchmark."""
    service = {"slots": [{"name": "field", "is_categorical": categorical}], "questions": {"field": ""}}
    return score_frame(task, service, {"field": list(accepted)}, {} if answer is None else {"field": answer})[1]["field"]


def sort_answer(answer, accepted, earlier):
    """Which of ANSWERS a decoded answer to a filled field is, by the same spelling up to case and spaces. `none` is no answer."""
    if answer is None:
        return ANSWERS.index("nothing")
    said = clean(answer)
    return ANSWERS.index("the right value" if said in accepted else "an earlier value" if said in earlier else "something else")


class Benchmark:
    """The frames of one dialogue set, its filled fields, and what every run answered."""

    def __init__(self, task, split, epochs=3):
        self.task, self.split, cfg = task, split, load(config_of(task, epochs))
        self.arms = trained(task, epochs)
        self.folders = {(arm, seed): folder(cfg, "state", arm, seed) for arm in self.arms for seed in cfg["seeds"]}
        self.saved = {run: read_rows(path) for run, out in self.folders.items() if (path := out / "eval" / f"{split}.jsonl").exists()}
        rows, fields = load_rows(task, split), load_fields(task)
        listed = {(name, slot["name"]): slot["is_categorical"] for name, service in fields[split].items() for slot in service["slots"]}
        self.frames, self.units, self.words, self.asked, self.count = [], [], [], [], len(rows)
        for d, row in enumerate(rows):
            changes, since, had = frame_changes(row), {}, defaultdict(set)
            for number, turn in enumerate(row["turns"], 1):
                for service, state in turn["frames"].items():
                    found = changes[turn["index"], service]
                    for kind in KINDS:
                        for f in found[kind]:
                            if kind != "kept":
                                since[service, f] = number
                            self.units.append((len(self.frames), f, KINDS.index(kind), number - since[service, f], (task, listed[service, f], tuple(state[f]))))
                            self.words.append((accepted := {clean(v) for v in state[f]}, set(had[service, f])))
                            had[service, f] |= accepted
                    self.frames.append({"dialogue": row["id"], "turn": turn["index"], "service": service, "row": d, "number": number,
                                        "seen": service in fields["train"], "qualifies": found["qualifies"]})
                    self.asked.append((fields[split][service]["questions"].keys(), state.keys()))
        column = lambda key: np.array([f[key] for f in self.frames])
        self.dialogue, self.number, self.seen, self.qualifies = (column(k) for k in ("row", "number", "seen", "qualifies"))
        self.at, self.kind, self.age = (np.array([u[i] for u in self.units]) for i in (0, 2, 3))
        self.joint, self.field, self.empty, self.given = {}, {}, {}, {}
        for arm in self.arms:
            runs = [self.answers(run) for run in self.saved if run[0] == arm]
            if runs:
                self.joint[arm], self.field[arm], self.empty[arm], self.given[arm] = (np.stack(x, 1) for x in zip(*runs))

    def seeds(self, arm):
        return [seed for name, seed in self.saved if name == arm]

    def answers(self, run):
        """Joint score of every frame, score of every filled field, the share of the other fields of a frame that were answered with `none`, and which
        of ANSWERS every filled field got."""
        saved = self.saved[run]
        assert [(r["dialogue"], r["turn"], r["service"]) for r in saved] == [(f["dialogue"], f["turn"], f["service"]) for f in self.frames], run
        joint, each = np.array([r["joint"] for r in saved]), np.array([field_score(*key, saved[i]["predicted"].get(f)) for i, f, _, _, key in self.units])
        extra = np.array([len(r["predicted"].keys() - state) for r, (_, state) in zip(saved, self.asked)])
        product = (extra == 0).astype(float)
        np.multiply.at(product, self.at, each)
        assert np.abs(product - joint).max() < 1e-5, f"{run}: the saved joint scores are not those of the saved answers"
        free = np.array([len(asked) - len(state) for asked, state in self.asked])
        given = np.array([sort_answer(saved[i]["predicted"].get(f), *words) for (i, f, *_), words in zip(self.units, self.words)])
        return joint, each, np.where(free > 0, 1 - extra / np.maximum(free, 1), np.nan), given

    def by_frame(self, kinds):
        """{arm: (frames, seeds)} mean score of the filled fields of these kinds in each frame, nan without one. And which frames have one."""
        chosen = np.isin(self.kind, [KINDS.index(k) for k in kinds])
        count = np.bincount(self.at[chosen], minlength=len(self.frames))
        with np.errstate(invalid="ignore"):
            found = {arm: np.stack([np.bincount(self.at[chosen], column, len(self.frames)) for column in each[chosen].T], 1) / count[:, None] for arm, each in self.field.items()}
        return found, count > 0

    def all_fields(self):
        """{arm: (frames, seeds)} mean score of all fields of a frame, with and without a value."""
        asked, active = (np.array([len(f[i]) for f in self.asked])[:, None] for i in (0, 1))
        filled = {arm: np.stack([np.bincount(self.at, column, len(self.frames)) for column in each.T], 1) for arm, each in self.field.items()}
        return {arm: (filled[arm] + np.where(asked > active, self.empty[arm] * (asked - active), 0)) / asked for arm in filled}

    def measures(self):
        """(subset, score, group, {arm: (units, seeds)}) of everything that is reported."""
        frames = lambda chosen=None: Dialogues(self.dialogue, self.count, chosen)
        everywhere = f"all {UNIT[self.task]}"
        yield everywhere, "JGA", frames(), self.joint
        if self.task == SGD:
            yield "seen services", "JGA", frames(self.seen), self.joint
            yield "unseen services", "JGA", frames(~self.seen), self.joint
        filled, some = self.by_frame(KINDS)
        yield everywhere, "filled fields", frames(some), filled  # on SGD the official average goal accuracy
        yield everywhere, "empty fields", frames(~np.isnan(next(iter(self.empty.values()))[:, 0])), self.empty
        if self.task == MULTIWOZ:
            yield everywhere, "slot accuracy", frames(), self.all_fields()
        yield "qualifying", "JGA", frames(self.qualifies), self.joint
        for kind in ("kept", "new"):
            yield "qualifying", f"{kind} fields", frames(self.qualifies), self.by_frame([kind])[0]
        changed, some = self.by_frame(["changed"])
        yield "a value changes", "changed fields", frames(some), changed
        for low, high in TURNS:
            yield f"user turn {label(low, high)}", "JGA", frames((low <= self.number) & (self.number <= high)), self.joint
        for low, high in AGES:
            chosen = (low <= self.age) & (self.age <= high)
            yield f"value set {label(low, high)} writes ago", "single filled fields", Dialogues(self.dialogue[self.at], self.count, chosen), self.field
        for kind in ("kept", "new", "changed"):
            for i, answer in enumerate(ANSWERS):
                if (kind, answer) != ("new", "an earlier value"):  # a field that never had a value has no earlier one
                    group = Dialogues(self.dialogue[self.at], self.count, self.kind == KINDS.index(kind))
                    yield f"answers to {kind} fields", answer, group, {arm: (given == i).astype(float) for arm, given in self.given.items()}


# --------------------------------------------------------------------------------------------------------- Series


class Documents(Loads):
    def size(self):
        return {"units": sum(map(len, self.rows.values())), "dialogues": None}


class Edits:
    """The new documents of the Series after five edits, to five facts or to one."""

    task, split, arms = "series", "fresh", ARMS

    def __init__(self, epochs=3):
        self.folders, self.saved = {}, {}
        for arm in ARMS:
            cfg = load(config_of("series", epochs, arm))
            for seed in cfg["seeds"]:
                self.folders[arm, seed] = folder(cfg, "state", arm, seed)
                if (path := self.folders[arm, seed] / "eval" / "fresh.npz").exists():
                    self.saved[arm, seed] = dict(np.load(path))
        self.rows = load_rows("series", "fresh")
        self.loads, n = np.array([r["load"] for r in self.rows]), max(SERIES_LOADS)
        self.gold, self.changed = np.full((len(self.rows), n), -2), np.zeros((len(self.rows), n), bool)
        for i, r in enumerate(self.rows):
            self.gold[i, : r["load"]] = r["values"]
            self.gold[i, r["changed"]], self.changed[i, r["changed"]] = r["new"], True
        self.untouched, self.last = np.array([r["a"] for r in self.rows]), np.array([r["changed"][-1] for r in self.rows])

    seeds = Benchmark.seeds

    def rates(self, arm):
        """{(condition, score): (documents, seeds)}"""
        rows, out = np.arange(len(self.rows)), []
        real = self.gold >= 0
        for name, seed in self.saved:
            if name == arm:
                right, again = self.saved[name, seed]["distinct.pred"] == self.gold, self.saved[name, seed]["repeated.pred"] == self.gold[rows[:, None], np.stack([self.untouched, self.last], 1)]
                H, E = (right & real & ~self.changed).sum(1) / (real & ~self.changed).sum(1), (right & self.changed).sum(1) / self.changed.sum(1)
                fifth, pair = right[rows, self.last], right[rows, self.untouched] & right[rows, self.last]
                out.append({("five facts", "H × E"): H * E, ("five facts", "H, untouched facts"): H, ("five facts", "E, changed facts"): E,
                            ("five facts", "last event's fact"): fifth, ("five facts", "fixed pair, both right"): pair,
                            ("one fact, five times", "last event's fact"): again[:, 1], ("one fact, five times", "fixed pair, both right"): again.all(1),
                            ("one fact − five facts", "last event's fact"): again[:, 1] - fifth.astype(float),
                            ("one fact − five facts", "fixed pair, both right"): again.all(1) - pair.astype(float)})
        return {key: np.stack([found[key].astype(float) for found in out], 1) for key in out[0]} if out else {}

    def measures(self):
        rates = {arm: found for arm in ARMS if (found := self.rates(arm))}
        for key in next(iter(rates.values())):
            yield *key, Documents(self.loads, SERIES_LOADS), {arm: found[key] for arm, found in rates.items()}
        for load_ in SERIES_LOADS:
            yield f"five facts, {load_} in the document", "H × E", Documents(self.loads, [load_]), {arm: found["five facts", "H × E"] for arm, found in rates.items()}


# --------------------------------------------------------------------------------------------------------- tables


def numbers(benchmark):
    """Every score with its interval, and every difference R minus another arm on their common seeds."""
    scores, differences, seeds = [], [], {arm: benchmark.seeds(arm) for arm in benchmark.arms}
    for subset, score, group, found in benchmark.measures():
        name = {"benchmark": TITLE[benchmark.task], "subset": subset, "score": score, **group.size()}
        if not name["units"]:
            continue
        for arm, values in found.items():
            got = summary(group, values)
            scores.append(name | {"arm": SHORT[arm], "seeds": len(seeds[arm])} | {k: got[k] for k in ("mean", "low", "high")} | {f"seed {s}": float(v) for s, v in zip(seeds[arm], got["per_seed"])})
        for arm in benchmark.arms[1:]:
            common = [s for s in seeds[R] if s in seeds[arm]]
            if common:
                got = summary(group, found[R][:, [seeds[R].index(s) for s in common]] - found[arm][:, [seeds[arm].index(s) for s in common]])
                differences.append(name | {"R minus": SHORT[arm], "seeds": len(common)} | {k: got[k] for k in ("mean", "low", "high")} | {f"seed {s}": float(v) for s, v in zip(common, got["per_seed"])})
    return scores, differences


def pick(rows, **wanted):
    found = [r for r in rows if all(r[k] == v for k, v in wanted.items())]
    return found[0] if found else None


def written(row, signed=False):
    """Mean with its interval, and the seeds in a second line."""
    if row is None:
        return None
    sign = "+" if signed else ""
    return f"{row['mean']:{sign}.1f} [{row['low']:.1f}, {row['high']:.1f}]<br>" + " / ".join(f"{v:{sign}.1f}" for k, v in row.items() if k.startswith("seed "))


def main_table(scores, differences, arms=ARMS):
    out = []
    for arm in arms:
        row = {"": LONG[arm]}
        for task in (MULTIWOZ, SGD):
            where = {"benchmark": TITLE[task], "subset": f"all {UNIT[task]}", "score": "JGA"}
            row[f"{TITLE[task]}: JGA"] = written(pick(scores, arm=SHORT[arm], **where))
            row[f"{TITLE[task]}: R minus this arm"] = written(pick(differences, **{"R minus": SHORT[arm]}, **where), signed=True) if arm != R else None
        out.append(row)
    return out


def wide(rows, by, columns, chosen, signed=False):
    """One line per subset and score, one column per arm."""
    out = []
    for name in dict.fromkeys((r["benchmark"], r["subset"], r["score"]) for r in rows if chosen(r)):
        where = dict(zip(("benchmark", "subset", "score"), name))
        size = pick(rows, **where)
        line = where | {"units": f"{size['units']:,}"} | ({"dialogues": f"{size['dialogues']:,}"} if size["dialogues"] else {})
        out.append(line | {f"{'R − ' if signed else ''}{SHORT[arm]}": written(pick(rows, **{by: SHORT[arm]}, **where), signed) for arm in columns})
    return out


def answer_table(scores):
    """What filled fields got as an answer, by what happened to their value in this turn. Means over seeds, for everything that was trained."""
    out = []
    for name in dict.fromkeys((r["benchmark"], r["subset"], r["score"]) for r in scores if r["subset"].startswith("answers to")):
        found = {r["arm"]: r for r in scores if (r["benchmark"], r["subset"], r["score"]) == name}
        size = next(iter(found.values()))["units"]
        out.append({"benchmark": name[0], "fields": f"{name[1].split()[2]}, {size:,}", "answer": name[2]} | {SHORT[arm]: f"{found[SHORT[arm]]['mean']:.1f}" for arm in SHORT if SHORT[arm] in found})
    return out


def verdicts(differences):
    """The decision rule of the brief for every comparator."""
    out = []
    for arm in OTHERS:
        rows = [pick(differences, **{"benchmark": TITLE[t], "subset": f"all {UNIT[t]}", "score": "JGA", "R minus": SHORT[arm]}) for t in (MULTIWOZ, SGD)]
        if None in rows:
            out.append({"R against": LONG[arm], "result": "not all runs are finished"})
            continue
        ahead = [all(v > 0 for k, v in r.items() if k.startswith("seed ")) and r["low"] > 0 for r in rows]
        behind = [all(v < 0 for k, v in r.items() if k.startswith("seed ")) and r["high"] < 0 for r in rows]
        words = ["ahead at every seed, interval above zero" if a else "behind at every seed, interval below zero" if b else "no consistent difference" for a, b in zip(ahead, behind)]
        three = all(r["seeds"] == 3 for r in rows)
        result = "consistent advantage of R" if all(ahead) and three else "consistent disadvantage of R" if all(behind) and three else "no consistent advantage across the benchmarks"
        out.append({"R against": LONG[arm]} | {TITLE[t]: w for t, w in zip((MULTIWOZ, SGD), words)} | {"result": result if three else "fewer than three seeds"})
    return out


def run_table(parts):
    """All cells, finished or not."""
    out = []
    for part in parts:
        for (arm, seed), path in part.folders.items():
            row = {"benchmark": TITLE[part.task], "arm": SHORT[arm], "seed": seed, "status": "not run"}
            if (path / "run.json").exists():
                about = json.loads((path / "run.json").read_text())
                row |= {"status": "in training", "precision": about["config"]["precision"], "commit": (about["commit"] or "")[:7], "added parameters": about.get("blend_gate_parameters", 0)}
            if (path / "selection.json").exists():
                done, counts = json.loads((path / "selection.json").read_text()), path / "eval" / f"{part.split}_counts.json"
                row |= {"status": "scored" if (arm, seed) in part.saved else "trained, not scored", "validation score by epoch": " / ".join(f"{100 * e['score']:.1f}" for e in done["epochs"]),
                        "chosen epoch": done["selected"]["epoch"], "updates": done["updates"], "hours": round(done["train_seconds"] / 3600, 2), "peak memory, GB": round(done["peak_memory_gb"] or 0, 1)}
                if counts.exists():
                    n = json.loads(counts.read_text())
                    row |= {"writes": n["writes"], "writer tokens per later write": round(n["later_write_tokens"] / n["later_writes"], 2), "questions": n["questions"],
                            "truncated answers": n["cut_answers"], "malformed answers": n["malformed_answers"]}
            out.append(row)
    return out


def curves(parts):
    """The development score and loss after every epoch of every finished run."""
    return [{"benchmark": TITLE[part.task], "arm": SHORT[arm], "seed": seed, "epoch": e["epoch"], "score": round(100 * e["score"], 4), "nll": round(e["nll"], 6)}
            for part in parts for (arm, seed), path in part.folders.items() if (path / "selection.json").exists() for e in json.loads((path / "selection.json").read_text())["epochs"]]


def write_predictions(part, path):
    """One line per frame or document with the answers of every run."""
    with lzma.open(path, "wt", preset=9) as f:
        if part.task == "series":
            for i, r in enumerate(part.rows):
                f.write(json.dumps({"document": r["id"], "load": r["load"], "asked_when_repeated": [r["a"], r["changed"][-1]], "right_after_five_facts_changed": part.gold[i, : r["load"]].tolist()} | {
                    f"{SHORT[arm]}/{seed}": {"five facts": saved["distinct.pred"][i, : r["load"]].tolist(), "one fact": saved["repeated.pred"][i].tolist()} for (arm, seed), saved in part.saved.items()}) + "\n")
            return
        for i, frame in enumerate(part.frames):
            f.write(json.dumps({k: frame[k] for k in ("dialogue", "turn", "service")} | {f"{SHORT[arm]}/{seed}": [saved[i]["joint"], saved[i]["predicted"]] for (arm, seed), saved in part.saved.items()},
                               ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------------------------- figure


def draw(scores, differences, path):
    """Where the lead comes from: single fields by the age of their value, and JGA of R minus every other arm by user turn."""
    from analyze import MUTED
    from analyze_step_decay import LINE, new_axes

    panels = ((scores, "arm", ARMS, "value set {} writes ago", AGES, "Filled fields that are right, %", "Writes since the value was set", "fields by the age of their value"),
              (differences, "R minus", OTHERS, "user turn {}", TURNS, "JGA of R minus this arm, points", "User turns so far", "lead of R by user turn"))
    fig, axes = new_axes(4, (10.5, 7.2), rows=2)
    for ax, (task, (rows, key, arms, words, bins, y, x, title)) in zip(axes, ((t, p) for t in (MULTIWOZ, SGD) for p in panels)):
        for shift, arm in enumerate(arms):
            found = [pick(rows, benchmark=TITLE[task], subset=words.format(label(*b)), **{key: SHORT[arm]}) for b in bins]
            places = [(i + 0.06 * (shift - len(arms) / 2), r) for i, r in enumerate(found) if r]
            if places:
                ax.plot([p for p, _ in places], [r["mean"] for _, r in places], **LINE | LOOK[arm])
                ax.vlines([p for p, _ in places], [r["low"] for _, r in places], [r["high"] for _, r in places], color=LOOK[arm]["color"], linewidth=1, alpha=0.6)
        if key == "R minus":
            ax.axhline(0, color=MUTED, linewidth=1)
        ax.set(title=f"{TITLE[task]}: {title}", xticks=range(len(bins)), xticklabels=[label(*b) for b in bins], xlabel=x, ylabel=y)
    from matplotlib.lines import Line2D

    order = (C, R, RMT, GATED, FIXED)
    fig.legend(handles=[Line2D([], [], label=LONG[a].strip("*"), **LINE | LOOK[a]) for a in order], loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)


# --------------------------------------------------------------------------------------------------------- report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--epochs", type=int, choices=LENGTHS, default=3)
    args = parser.parse_args()
    split, epochs = args.split, args.epochs
    dialogues = [Benchmark(task, split, epochs) for task in (MULTIWOZ, SGD)]
    parts = dialogues + ([Edits(epochs)] if split == "test" else [])
    scored = [p for p in parts if any(arm == R for arm, _ in p.saved)]
    if not scored:
        raise SystemExit(f"No run of Residual Coconut has predictions for {split} yet")
    out = report_folder(epochs) / split
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor() as pool:  # the compression runs beside the intervals
        packed = [pool.submit(write_predictions, part, out / f"predictions_{part.task}.jsonl.xz") for part in parts]
        scores, differences = ([row for rows in lists for row in rows] for lists in zip(*map(numbers, scored)))
    [job.result() for job in packed]
    runs = run_table(parts)
    for name, rows in (("scores", scores), ("differences", differences), ("runs", runs), ("curves", curves(parts))):
        write_csv(out / f"{name}.csv", [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    draw(scores, differences, out / "figure.png")

    show = lambda rows: table(rows, list(dict.fromkeys(k for r in rows for k in r)))
    breakdown = lambda r: r["benchmark"] != "Series" and not r["subset"].startswith(("user turn", "value set", "answers to"))
    series = lambda r: r["benchmark"] == "Series" and "in the document" not in r["subset"]
    missing = [f"{r['benchmark']} {r['arm']} seed {r['seed']}" for r in runs if r["status"] != "scored"]
    sets, arms = "development sets" if split == "val" else "test sets", trained(MULTIWOZ, epochs)
    references = ["The two references have no memory between the turns, so they have no update rule. At every user turn a freshly written vector answers the questions: written from the last exchange alone, "
                  "or from the whole dialogue so far. They show what a memory is worth and what is lost without the history, and they are no part of the decision rule.", ""]
    lines = [f"# Online state tracking with one vector: {sets}" + (f", {epochs} epochs" if epochs != 3 else ""), "",
             f"Built by `python -m recall.online_report --split {split}{f' --epochs {epochs}' if epochs != 3 else ''}` from saved predictions. {len(runs) - len(missing)} of {len(runs)} runs are scored. "
             + (f"Not scored: {', '.join(missing)}. " if missing else "") + f"[DESIGN.md]({'../' * (1 + (epochs != 3))}DESIGN.md) has the task, the arms and the predictions.", "",
             "Both benchmarks are used as one-vector streaming adaptations: the model never sees the history again, so the scores cannot be compared with published ones. "
             "All numbers are percentages or percentage points. The first line of a cell is the mean over seeds with its 95% interval over whole dialogues (Series: documents within each load), "
             "the second line has the seeds 17 / 29 / 43. The intervals do not include the variation between seeds.", "",
             "## Joint goal accuracy", "", f"MultiWOZ 2.4: share of all user turns with all 30 fields right. SGD: official score over all user frames (`#ALL_SERVICES`).", "",
             show(main_table(scores, differences, arms)), *references * (arms != ARMS), "Decision rule of the brief: a consistent advantage needs a gain at every seed and an interval above zero on both benchmarks.", "", show(verdicts(differences)),
             "## Dialogue breakdown", "",
             "Qualifying: the turn keeps a filled field, fills one that never had a value, and changes nothing else. Kept, new and changed fields are averaged within a turn or frame first. "
             "Filled and empty fields are those with and without a value in the reference. The score of the filled fields on SGD is the official average goal accuracy, "
             "and slot accuracy counts all 30 fields of a MultiWOZ turn.", "", show(wide(scores, "arm", arms, breakdown)),
             show(wide(differences, "R minus", arms[1:], breakdown, signed=True)),
             "What a filled field got as an answer, in percent of all such fields. This table was added after the validation results of seed 17. An answer counts as right here if it is one of the accepted "
             "spellings, up to case and spaces, so there is no partial credit. An earlier value is one that the field had before in the same dialogue. The intervals are in the CSV files.", "", show(answer_table(scores)),
             "![Filled fields by the age of their value, and the lead of R in joint goal accuracy by user turn](figure.png)", ""]
    if split == "test" and any(r["benchmark"] == "Series" for r in scores):
        lines += ["## Series: five edits to different facts or to one", "",
                  "6,000 new documents with 6, 8 or 16 facts. H × E is the chance that a random untouched and a random changed fact are both right, a different number from the sampled-pair score of the earlier study. "
                  "The fixed pair is one untouched fact and the fact of the last event, which brings the same value in both conditions.", "", show(wide(scores, "arm", ARMS, series)),
                  show(wide(differences, "R minus", OTHERS, series, signed=True))]
    lines += ["## Runs", "", show(runs), "Files: [scores.csv](scores.csv) and [differences.csv](differences.csv) hold every number, also by user turn, by age, by answer and by load. [curves.csv](curves.csv) has the development scores by epoch. "
              + ", ".join(f"[predictions_{p.task}.jsonl.xz](predictions_{p.task}.jsonl.xz)" for p in parts) + " hold the answers of every run with the IDs of the release"
              + (". In the Series file, answers are token ids." if split == "test" else "."), ""]
    (out / "report.md").write_text("\n".join(lines))
    print(out / "report.md")


if __name__ == "__main__":
    main()
