"""Tables and figures of the paper on the online study, from the report files of both training lengths. Needs no GPU, weights or predictions.

    python -m recall.online_paper        # after recall.online_report (both splits) and scripts/explore_online.py, each with and without --epochs 6

Writes results/recall/online_memory/paper/: tables/*.tex for paper.tex, figures/*.pdf with a .png of each, and numbers.json with the few numbers of the
text that are in no other file. The longer training is the main result, see "Longer training" in DESIGN.md.
"""

import csv
import json
import math

import numpy as np

from recall.dialogue import MULTIWOZ, SGD
from recall.online_report import AGES, ARMS, C, FIXED, GATED, KINDS, LAST, LENGTHS, LOOK, OTHERS, R, RMT, SHORT, TITLE, TURNS, UNIT, WHOLE, label, pick, report_folder

NAME = {R: r"\textbf{Residual Coconut}", C: "Coconut", RMT: "RMT-1", GATED: "Gated blend", FIXED: "Fixed blend", LAST: "Last exchange only", WHOLE: "Whole dialogue"}
GREY = {LAST: dict(color="#8a8a8a", marker="", linestyle=(0, (1, 1.2))), WHOLE: dict(color="#4d4d4d", marker="")}  # the references, which are no update rules
SETS, SERIES = (MULTIWOZ, SGD), "series"
MAIN, SHORTER = LENGTHS[::-1]
T_TWO = 4.302653  # 97.5% point of the t distribution with two degrees of freedom, for three seeds
WORDS = {3: "Three", 6: "Six"}


def rows_of(epochs, split, name):
    """One CSV file of the report, with numbers as numbers."""
    def value(text):
        try:
            return float(text)
        except ValueError:
            return text

    with open(report_folder(epochs) / split / f"{name}.csv") as f:
        return [{k: value(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]


class Numbers:
    """All scores and differences of one training length on the test sets."""

    def __init__(self, epochs, split="test"):
        self.scores, self.differences, self.runs = (rows_of(epochs, split, name) for name in ("scores", "differences", "runs"))
        unfinished = [r for r in self.runs if r["status"] != "scored"]
        if unfinished:
            raise SystemExit(f"{len(unfinished)} runs with {epochs} epochs are not scored on {split} yet")

    def score(self, task, subset, score, arm):
        return pick(self.scores, benchmark=TITLE[task], subset=subset, score=score, arm=SHORT[arm])

    def lead(self, task, subset, score, arm):
        """R minus this arm."""
        return pick(self.differences, benchmark=TITLE[task], subset=subset, score=score, **{"R minus": SHORT[arm]})


def whole(task):
    return f"all {UNIT[task]}"


def by_seed(row):
    return np.array([v for k, v in row.items() if k.startswith("seed ")])


def over_seeds(row):
    """95% t interval that takes the three seeds as a sample of possible trainings."""
    each = by_seed(row)
    half = T_TWO * each.std(ddof=1) / math.sqrt(len(each))
    return each.mean() - half, each.mean() + half


# ----------------------------------------------------------------------------------------------------- LaTeX


def number(value, signed=False):
    text = f"{value:{'+' if signed else ''}.1f}"
    return f"${text}$" if text[0] in "+-" else text


def interval(low, high):
    return rf"{{\footnotesize $[{low:.1f}, {high:.1f}]$}}"


def clear(row):
    """All seeds have the same sign and the interval is without zero."""
    return (row["low"] > 0 or row["high"] < 0) and abs(np.sign(by_seed(row)).sum()) == len(by_seed(row))


def lead_cell(row):
    """Mean with its interval, and a star if the difference is clear."""
    return f"{number(row['mean'], True)}{'$^*$' if clear(row) else ''} {interval(row['low'], row['high'])}"


def tabular(align, head, *blocks):
    """A booktabs table. Blocks are lists of rows, separated by a rule."""
    line = lambda cells: " & ".join(cells) + r" \\"
    body = "\n\\midrule\n".join("\n".join(row if isinstance(row, str) else line(row) for row in block) for block in blocks)
    return "\n".join([rf"\begin{{tabular}}{{@{{}}{align}@{{}}}}", r"\toprule", *(row if isinstance(row, str) else line(row) for row in head), r"\midrule", body, r"\bottomrule", r"\end{tabular}", ""])


def best(cells, values):
    """The highest mean of a row in bold."""
    top = max(round(v, 1) for v in values)
    return [rf"\textbf{{{c}}}" if round(v, 1) == top else c for c, v in zip(cells, values)]


def span(n, text, align="c"):
    return rf"\multicolumn{{{n}}}{{{align}}}{{{text}}}"


def main_table(numbers):
    head = [["", *(span(2, TITLE[t]) for t in SETS)], r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", ["Update rule", *["JGA", "Residual minus this"] * 2]]
    blocks = []
    for epochs in (MAIN, SHORTER):
        n, block = numbers[epochs], [span(5, rf"\emph{{{WORDS[epochs]} epochs}}", "@{}l@{}") + r" \\"]
        columns = {t: best(*zip(*[(number(v), v) for v in (n.score(t, whole(t), "JGA", arm)["mean"] for arm in ARMS)])) for t in SETS}
        for i, arm in enumerate(ARMS):
            block.append([NAME[arm], *(cell for t in SETS for cell in (columns[t][i], "" if arm == R else lead_cell(n.lead(t, whole(t), "JGA", arm))))])
        blocks.append(block)
        if epochs == MAIN:
            blocks.append([span(5, rf"\emph{{References without a memory, {WORDS[epochs].lower()} epochs}}", "@{}l@{}") + r" \\",
                           *([NAME[arm], *(cell for t in SETS for cell in (number(n.score(t, whole(t), "JGA", arm)["mean"]), lead_cell(n.lead(t, whole(t), "JGA", arm))))] for arm in (LAST, WHOLE))])
    return tabular("lclcl", head, *blocks)


def score_rows(n, wanted, compare=C, ends=False):
    """One line per (words, task, subset, score) with all arms and R minus one of them. ends: between the two references."""
    out = []
    for words, task, subset, score in wanted:
        values = [n.score(task, subset, score, arm)["mean"] for arm in ARMS]
        cells = [number(v) for v in values] if subset.startswith("one fact −") else best([number(v) for v in values], values)
        if ends:
            first, last = (number(n.score(task, subset, score, arm)["mean"]) for arm in (LAST, WHOLE))
            cells = [first, *cells, last]
        out.append([words, *cells, lead_cell(n.lead(task, subset, score, compare))])
    return out


SCORES_HEAD = [["", *(NAME[arm].replace("Residual Coconut", "Residual").replace(" blend", "") for arm in ARMS), "Residual $-$ Coconut"]]


def breakdown_table(n):
    blocks = []
    for task in SETS:
        unit = UNIT[task].split()[1]
        blocks.append([span(9, rf"\emph{{{TITLE[task]}}}", "@{}l@{}") + r" \\", *score_rows(n, [
            ("Kept fields", task, "qualifying", "kept fields"), ("New fields", task, "qualifying", "new fields"), (f"JGA of these {unit}", task, "qualifying", "JGA"),
            ("Changed fields", task, "a value changes", "changed fields")], ends=True)])
    label_, *arms, lead = SCORES_HEAD[0]
    return tabular("lcccccccl", [["", "Last", *[""] * 5, "Whole", ""], [label_, "exchange", *arms, "dialogue", lead]], *blocks)


def series_table(n):
    five, one, gap = "five facts", "one fact, five times", "one fact − five facts"
    return tabular("lcccccl", SCORES_HEAD,
                   [span(7, r"\emph{Five different facts change}", "@{}l@{}") + r" \\", *score_rows(n, [
                       (r"Untouched and changed fact ($H\!\times\!E$)", SERIES, five, "H × E"), ("Untouched facts ($H$)", SERIES, five, "H, untouched facts"),
                       ("Changed facts ($E$)", SERIES, five, "E, changed facts"), ("Fact of the last event", SERIES, five, "last event's fact")])],
                   [span(7, r"\emph{One fact changes five times}", "@{}l@{}") + r" \\", *score_rows(n, [
                       ("Its last value", SERIES, one, "last event's fact"), ("This and an untouched fact", SERIES, one, "fixed pair, both right")])],
                   [span(7, r"\emph{One fact minus five facts}", "@{}l@{}") + r" \\", *score_rows(n, [
                       ("Fact of the last event", SERIES, gap, "last event's fact"), ("This and an untouched fact", SERIES, gap, "fixed pair, both right")])])


def secondary_table(n):
    return tabular("lcccccl", SCORES_HEAD, [span(7, r"\emph{MultiWOZ 2.4}", "@{}l@{}") + r" \\", *score_rows(n, [
        ("Slot accuracy, all 30 fields", MULTIWOZ, whole(MULTIWOZ), "slot accuracy"), ("Fields with a value", MULTIWOZ, whole(MULTIWOZ), "filled fields"),
        ("Fields without a value", MULTIWOZ, whole(MULTIWOZ), "empty fields")])],
        [span(7, r"\emph{SGD}", "@{}l@{}") + r" \\", *score_rows(n, [
            ("JGA, seen services", SGD, "seen services", "JGA"), ("JGA, unseen services", SGD, "unseen services", "JGA"),
            ("Average goal accuracy", SGD, whole(SGD), "filled fields"), ("Fields without a value", SGD, whole(SGD), "empty fields")])])


def seeds_table(numbers):
    head = [["", "", *(span(1, f"Seed {s}") for s in (17, 29, 43)), "Mean", "Dialogues", "Seeds"]]
    blocks = []
    for epochs in (MAIN, SHORTER):
        for task in SETS:
            block = [span(8, rf"\emph{{{TITLE[task]}, {WORDS[epochs].lower()} epochs}}", "@{}l@{}") + r" \\"]
            for arm in OTHERS:
                row = numbers[epochs].lead(task, whole(task), "JGA", arm)
                block.append([r"\quad", NAME[arm], *(number(v, True) for v in by_seed(row)), number(row["mean"], True), interval(row["low"], row["high"]), interval(*over_seeds(row))])
            blocks.append(block)
    return tabular("@{}l@{}lcccccc", head, *blocks)


def answers_table(n):
    """What filled fields got as an answer. The parts of one kind add up to 100."""
    blocks = []
    for task in SETS:
        block = [span(6, rf"\emph{{{TITLE[task]}}}", "@{}l@{}") + r" \\"]
        for kind in KINDS[:3]:
            for answer in ("the right value", "an earlier value", "nothing", "something else"):
                if n.score(task, f"answers to {kind} fields", answer, R):
                    count = int(n.score(task, f"answers to {kind} fields", answer, R)["units"])
                    words = rf"{kind.capitalize()} ({count:,}): {answer}" if answer == "the right value" else rf"\quad {answer}"
                    block.append([words, *(number(n.score(task, f"answers to {kind} fields", answer, arm)["mean"]) for arm in ARMS)])
        blocks.append(block)
    return tabular("lccccc", [SCORES_HEAD[0][:-1]], *blocks)


def outcome(row, expected, before=None):
    """What became of a predicted sign. before: the lead with three epochs, if a smaller one was predicted."""
    if not expected:
        return "open"
    if row["mean"] * expected < 0:
        return "no, the opposite" if clear(row) else "no"
    if not clear(row):
        return "not clear"
    return "yes" if before is None or abs(row["mean"]) < abs(before["mean"]) else "yes, but not by less"


def predictions_table(numbers):
    """The predictions of "Longer training" in DESIGN.md. The first nine were written before the first run with six epochs, the others before the first run of a reference."""
    jga, five, one = "JGA", ("five facts", "H × E"), ("one fact, five times", "last event's fact")
    kept, changed = ("qualifying", "kept fields"), ("a value changes", "changed fields")
    wanted = [(1, MULTIWOZ, jga, C, 1, True), (2, SGD, jga, C, 0, False), (3, MULTIWOZ, jga, RMT, 1, True), (3, SGD, jga, RMT, 0, False), (4, MULTIWOZ, jga, GATED, -1, False),
              (4, SGD, jga, GATED, -1, False), (5, MULTIWOZ, jga, FIXED, 1, False), (5, SGD, jga, FIXED, -1, False), (6, MULTIWOZ, kept, C, 1, False), (6, SGD, kept, C, 1, False),
              (7, MULTIWOZ, changed, C, -1, False), (7, SGD, changed, C, -1, False), (8, SERIES, five, C, 1, False), (8, SERIES, five, RMT, 1, False), (8, SERIES, five, FIXED, 1, False),
              (8, SERIES, five, GATED, 0, False), (9, SERIES, one, C, -1, False), (9, SERIES, one, RMT, -1, False),
              *((10, task, jga, LAST, 1, False) for task in SETS), *((11, task, jga, WHOLE, -1, False) for task in SETS), *((12, task, changed, LAST, -1, False) for task in SETS)]
    words = {kept: "kept fields", changed: "changed fields", five: r"five facts, $H\!\times\!E$", one: "last of five values"}
    block, last = [], None
    for i, task, what, arm, expected, by_less in wanted:
        subset, score = (whole(task), jga) if what == jga else what
        row, before = numbers[MAIN].lead(task, subset, score, arm), None if arm in (LAST, WHOLE) else numbers[SHORTER].lead(task, subset, score, arm)
        block.append([str(i) if i != last else "", f"{TITLE[task]}, {words.get(what, jga)}", NAME[arm], {1: "higher", -1: "lower", 0: "open"}[expected] + (", by less" if by_less else ""),
                      lead_cell(before) if before else "", lead_cell(row), outcome(row, expected, before if by_less else None)])
        last = i
    return tabular("rllllll", [["", "Score", "Residual against", "Prediction", "Three epochs", "Six epochs", "Holds?"]], block)


def cost_table(numbers):
    head = [["", "Added", *(span(2, TITLE[t]) for t in SETS), "Series"], r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-7}",
            ["Update rule", "parameters", *["tokens per write", "hours"] * 2, "hours"]]
    block, runs = [], numbers[MAIN].runs
    for arm in (*ARMS, LAST, WHOLE):
        of = lambda task, key: np.mean([r[key] for r in runs if r["benchmark"] == TITLE[task] and r["arm"] == SHORT[arm]])
        added = int(of(MULTIWOZ, "added parameters"))
        block.append([NAME[arm], f"{added:,}" if added else "0", *(cell for t in SETS for cell in (f"{of(t, 'writer tokens per later write'):.1f}", f"{of(t, 'hours'):.1f}")),
                      "" if arm in (LAST, WHOLE) else f"{of(SERIES, 'hours'):.1f}"])
    return tabular("lrccccc", head, block[: len(ARMS)], block[len(ARMS) :])


# --------------------------------------------------------------------------------------------------- figures


def axes(n, size, **more):
    from analyze_step_decay import new_axes
    import matplotlib.pyplot as plt

    fig, found = new_axes(n, size, **more)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5, "axes.titlesize": 9})
    return fig, found


def finish(fig, folder, name, arms=ARMS):
    from matplotlib.lines import Line2D
    from analyze_step_decay import LINE
    import matplotlib.pyplot as plt

    order = [a for a in (C, R, RMT, GATED, FIXED, LAST, WHOLE) if a in arms]
    plain = {**NAME, R: "Residual Coconut"}
    fig.legend(handles=[Line2D([], [], label=plain[a], **LINE | (LOOK | GREY)[a]) for a in order], loc="outside lower center", ncols=len(order) if len(order) <= 5 else 4, frameon=False, fontsize=8.5)
    for kind in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{kind}", dpi=200)
    plt.close(fig)


def spread(ax, places, rows, arm, low="low", high="high", **more):
    from analyze_step_decay import LINE

    look = (LOOK | GREY)[arm]
    ax.plot(places, [r["mean"] for r in rows], **LINE | look | more)
    ax.vlines(places, [r[low] for r in rows], [r[high] for r in rows], color=look["color"], linewidth=1, alpha=0.6)


def curve_figure(folder):
    """Development JGA after every epoch, and how far R is ahead. The lines are means, the bars reach from the lowest to the highest seed."""
    from analyze import MUTED

    found, epochs = rows_of(MAIN, "val", "curves"), range(1, MAIN + 1)
    at = lambda task, arm: np.array([[pick(found, benchmark=TITLE[task], arm=SHORT[arm], seed=float(s), epoch=float(e))["score"] for s in (17, 29, 43)] for e in epochs])
    rows = lambda values: [{"mean": v.mean(), "low": v.min(), "high": v.max()} for v in values]
    fig, panels = axes(4, (6.5, 4.9), rows=2)
    for i, task in enumerate(SETS):
        for shift, arm in enumerate(ARMS):
            places = [e + 0.05 * (shift - 2) for e in epochs]
            spread(panels[i], places, rows(at(task, arm)), arm)
            if arm != R:
                spread(panels[2 + i], places, rows(at(task, R) - at(task, arm)), arm)
        panels[i].set(title=f"{TITLE[task]}, development set", ylabel="JGA, %" if not i else "")
        panels[2 + i].axhline(0, color=MUTED, linewidth=1)
        panels[2 + i].set(title=f"{TITLE[task]}: lead of Residual Coconut", xlabel="Epochs of training", ylabel="Points of JGA" if not i else "")
    for ax in panels:
        ax.set_xticks(list(epochs))
    finish(fig, folder, "curves")


def age_figure(n, folder):
    """Filled fields that are right by the number of writes since their value was set, and the lead of R in JGA by user turn. Bars: 95% over dialogues.
    The two references are in grey."""
    from analyze import MUTED

    fig, panels = axes(4, (6.5, 5.1), rows=2)
    for i, task in enumerate(SETS):
        for arm in GREY:
            spread(panels[i], range(len(AGES)), [n.score(task, f"value set {label(*b)} writes ago", "single filled fields", arm) for b in AGES], arm, zorder=1)
        for shift, arm in enumerate(ARMS):
            move = 0.06 * (shift - 2)
            spread(panels[i], [k + move for k in range(len(AGES))], [n.score(task, f"value set {label(*b)} writes ago", "single filled fields", arm) for b in AGES], arm)
            if arm != R:
                spread(panels[2 + i], [k + move for k in range(len(TURNS))], [n.lead(task, f"user turn {label(*b)}", "JGA", arm) for b in TURNS], arm)
        panels[i].set(title=f"{TITLE[task]}: fields by the age of their value", xticks=range(len(AGES)), xticklabels=[label(*b) for b in AGES], xlabel="Writes since the value was set",
                      ylabel="Right, %" if not i else "")
        panels[2 + i].axhline(0, color=MUTED, linewidth=1)
        panels[2 + i].set(title=f"{TITLE[task]}: lead of Residual Coconut", xticks=range(len(TURNS)), xticklabels=[label(*b) for b in TURNS], xlabel="User turns so far",
                          ylabel="Points of JGA" if not i else "")
    finish(fig, folder, "age", ARMS + (LAST, WHOLE))


def tradeoff_figure(n, folder):
    """Keeping against replacing. Small marks are seeds, large ones their means. Up and to the right is better."""
    wanted = ((MULTIWOZ, ("qualifying", "kept fields"), ("a value changes", "changed fields"), "Kept fields right, %", "Changed fields right, %"),
              (SGD, ("qualifying", "kept fields"), ("a value changes", "changed fields"), "Kept fields right, %", ""),
              (SERIES, ("five facts", "H, untouched facts"), ("one fact, five times", "last event's fact"), "Untouched facts right, %", "Last of five values right, %"))
    fig, panels = axes(3, (6.5, 2.6))
    for ax, (task, x, y, across, up) in zip(panels, wanted):
        for arm in ARMS:
            a, b = (n.score(task, *key, arm) for key in (x, y))
            mark = dict(color=LOOK[arm]["color"], marker=LOOK[arm]["marker"], linestyle="none")
            ax.plot(by_seed(a), by_seed(b), markersize=3.5, alpha=0.55, markeredgewidth=0, **mark)
            ax.plot(a["mean"], b["mean"], markersize=8, markeredgecolor="white", markeredgewidth=0.8, **mark)
        ax.set(title=TITLE[task], xlabel=across, ylabel=up)
        ax.margins(0.12)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    finish(fig, folder, "tradeoff")


def share_figure(folder):
    """Which share of the vector the latest write has. Means over seeds, bars from the lowest to the highest seed."""
    found = json.loads((report_folder(MAIN) / "exploratory.json").read_text())
    fig, panels = axes(2, (6.5, 2.7))
    for i, task in enumerate(SETS):
        for shift, arm in enumerate(ARMS):
            values = np.array([found[f"{task} {arm} {s}"]["new"] for s in (17, 29, 43)]).T
            spread(panels[i], [t + 0.06 * (shift - 2) for t in range(1, len(values) + 1)], [{"mean": v.mean(), "low": v.min(), "high": v.max()} for v in values], arm)
        panels[i].set(title=TITLE[task], xlabel="Writes after the first turn", ylabel="Share of the latest write, %" if not i else "", ylim=(0, None))
    finish(fig, folder, "share")


# ------------------------------------------------------------------------------------------------------- text


def share(n, task, arm, seed=None):
    """How far a rule gets from no memory (0) to reading everything again (1), in test JGA."""
    low, value, high = (n.score(task, whole(task), "JGA", a)[f"seed {seed}" if seed else "mean"] for a in (LAST, arm, WHOLE))
    return (value - low) / (high - low)


def text_numbers(numbers):
    """Numbers of the text that no table has."""
    curves = {e: rows_of(e, "val", "curves") for e in LENGTHS}
    score = {e: {(r["benchmark"], r["arm"], int(r["seed"]), int(r["epoch"])): r["score"] for r in rows} for e, rows in curves.items()}
    out = {"same seed trained twice": {}, "lead of R over Coconut on the development sets by epoch": {}, "chosen epochs": {}}
    for task in SETS:
        for epoch in range(1, SHORTER + 1):
            gaps = np.array([score[MAIN][key] - score[SHORTER][key] for key in score[SHORTER] if key[0] == TITLE[task] and key[3] == epoch])
            out["same seed trained twice"][f"{TITLE[task]}, epoch {epoch}"] = {
                "pairs": len(gaps), "mean difference": round(gaps.mean(), 3), "standard deviation of one training": round(math.sqrt((gaps**2).mean() / 2), 3), "largest": round(np.abs(gaps).max(), 3)}
        for epochs in LENGTHS:
            lead = [np.mean([score[epochs][TITLE[task], "R", s, e] - score[epochs][TITLE[task], "C", s, e] for s in (17, 29, 43)]) for e in range(1, epochs + 1)]
            out["lead of R over Coconut on the development sets by epoch"][f"{TITLE[task]}, {epochs} epochs"] = [round(v, 2) for v in lead]
    out["share of the way from the last exchange to the whole dialogue, JGA"] = {TITLE[task]: {
        SHORT[arm]: {"mean": round(100 * share(numbers[MAIN], task, arm), 1), "by seed": [round(100 * share(numbers[MAIN], task, arm, s), 1) for s in (17, 29, 43)]} for arm in ARMS} for task in SETS}
    for epochs in LENGTHS:
        for task in (*SETS, SERIES):
            out["chosen epochs"][f"{TITLE[task]}, {epochs} epochs"] = sorted(int(r["chosen epoch"]) for r in numbers[epochs].runs if r["benchmark"] == TITLE[task])
    return out


def main():
    numbers, out = {epochs: Numbers(epochs) for epochs in LENGTHS}, report_folder() / "paper"
    tables, figures = out / "tables", out / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    main_ = numbers[MAIN]
    for name, text in (("main", main_table(numbers)), ("breakdown", breakdown_table(main_)), ("series", series_table(main_)), ("secondary", secondary_table(main_)),
                       ("seeds", seeds_table(numbers)), ("answers", answers_table(main_)), ("predictions", predictions_table(numbers)), ("cost", cost_table(numbers))):
        (tables / f"{name}.tex").write_text(f"% Built by python -m recall.online_paper. Do not edit.\n{text}")
    curve_figure(figures)
    age_figure(main_, figures)
    tradeoff_figure(main_, figures)
    share_figure(figures)
    (out / "numbers.json").write_text(json.dumps(text_numbers(numbers), indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
