"""Exploratory numbers of the online study, made after the test. They help to read the result and change no score, setting or decision.

    python scripts/explore_online.py      # the saved answers and the trained models of all dialogue runs, about two minutes on one GPU
    python scripts/explore_online.py --epochs 6      # the same for the longer training, in results/recall/online_memory/six_epochs/

1. How much the main result depends on single training runs: every seed with its own interval, and a t interval over the three seeds. Also for the
   other arms against Coconut.
2. How often a value is right in the turn that brings it, by user turn.
3. Which share of the vector that the reader gets comes from the latest write, and what the gate keeps.

Writes results/recall/online_memory/exploratory.md and exploratory.json.
"""

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import table
from checkpoints import DEVICE, autocast
from recall.analyze import summary
from recall.data import load_rows
from recall.dialogue import DIALOGUES, dialogue_episodes, load_fields, stream_batch
from recall.online_report import (ARMS, C, FIXED, GATED, KINDS, LENGTHS, OTHERS, R, RMT, SHORT, TITLE, TURNS, Benchmark, Dialogues, config_of, label,
                                  report_folder)
from recall.runs import load, load_trained

PAIRS = (*((R, arm) for arm in OTHERS), (RMT, C), (GATED, C), (FIXED, C), (GATED, FIXED))
T_TWO = 4.302653  # 97.5% point of the t distribution with two degrees of freedom, for three seeds
WRITES, STREAMS = 7, 96  # later writes that are looked at, and validation dialogues that have them all


# --------------------------------------------------------------------------------------------- from saved answers


def saved_answers(task, split, epochs):
    """Differences in JGA for single seeds, and fields that got their first value in this turn."""
    b, found = Benchmark(task, split, epochs), {"seeds": [], "new": []}
    frames, number = Dialogues(b.dialogue, b.count), b.number[b.at]
    for one, other in PAIRS:
        gap = b.joint[one] - b.joint[other]
        got, (low, high) = summary(frames, gap), 100 * frames.interval(gap)
        each = np.array(got["per_seed"])
        half = T_TWO * each.std(ddof=1) / math.sqrt(3)
        found["seeds"].append({"difference": f"{SHORT[one]} − {SHORT[other]}", "mean": [got["mean"], got["low"], got["high"]], "over seeds": [each.mean() - half, each.mean() + half]}
                              | {str(s): [each[i], low[i], high[i]] for i, s in enumerate(b.seeds(one))})
    for first, last in TURNS:
        group = Dialogues(b.dialogue[b.at], b.count, (b.kind == KINDS.index("new")) & (first <= number) & (number <= last))
        gaps = {SHORT[arm]: summary(group, b.field[R] - b.field[arm]) for arm in OTHERS}
        found["new"].append({"turn": label(first, last), "fields": len(group.units), "right": {SHORT[arm]: 100 * float(group.mean(b.field[arm]).mean()) for arm in ARMS},
                             "R minus": {arm: [g["mean"], g["low"], g["high"], *g["per_seed"]] for arm, g in gaps.items()}})
    return found


# ------------------------------------------------------------------------------------------- from trained models


def parts(model, method, s, x, z, after, added):
    """(old, new, total, gate): what the reader gets after a write as a sum. D = z - x - added is what the transformer blocks contributed in this pass.
    With its scale held at the value it has here, the final norm is linear. The rest, total - old - new, is the position embedding and the bias."""
    norm = model.backbone.final_norm
    scale = norm.weight / ((z if method.blend else after).var(-1, unbiased=False, keepdim=True) + norm.eps).sqrt()
    linear = lambda v: scale * (v - v.mean(-1, keepdim=True))
    D = z - x - added
    if not method.blend:
        return linear(s if method.arm == R else x), linear(D), norm(after), None
    g = torch.sigmoid(model.gate(torch.cat([s, norm(z)], -1))) if model.gate else torch.full_like(s, method.mix)
    return (1 - g) * s + g * linear(x), g * linear(D), after, g


@torch.no_grad()
def shares(task, arm, seed, epochs):
    """For each of the first later writes, its share in the vector: the covariance of the new part and the whole over dialogues, summed over the
    coordinates and divided by the variance of the whole. What all dialogues have in common does not count. Also the share 1 - g that a gate keeps."""
    cfg = load(config_of(task, epochs), seed)
    model, tok, method = load_trained(cfg, "state", arm, seed)
    rows = [r for r in load_rows(task, "val") if len(r["turns"]) > WRITES][::3][:STREAMS]
    batch, trace = stream_batch(dialogue_episodes(tok, task, rows, load_fields(task)), model.backbone.marker_ids.tolist(), tok.pad_token_id, DEVICE)[0], []
    with autocast(cfg):
        first = model.core.start(batch["document"], batch["document_mask"]).s
        model.strict_states(first, method, batch["events"], WRITES + 1, turns=batch["turns"], trace=trace)
    varies, out, kept = lambda v: (v - v.mean(0)).double(), [], []
    for t, (s, x, z, after) in enumerate(trace, 1):
        last = batch["events"][t][1][: len(s)].sum(1) + (arm == "online_rmt")  # the position of the last input
        old, new, total, g = parts(model, method, *(v.float() for v in (s, x, z, after)), model.backbone.added(last))
        whole = varies(total).pow(2).sum()
        by_new, by_old = ((varies(v) * varies(total)).sum() / whole for v in (new, old))
        assert abs(by_new + by_old - 1) < 0.02, (task, arm, seed, t)
        out.append(100 * float(by_new))
        kept.append(None if g is None else 1 - g)
    if kept[0] is None:
        return {"new": out}
    return {"new": out, "kept": [100 * float(k.mean()) for k in kept], "left of a vector after these writes": 100 * float(torch.stack(kept).prod(0).mean())}


# --------------------------------------------------------------------------------------------------------- tables


def with_interval(v):
    return f"{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, choices=LENGTHS, default=3)
    epochs = parser.parse_args().epochs
    seeds = load(config_of(DIALOGUES[0], epochs))["seeds"]
    with ProcessPoolExecutor(6, get_context("spawn")) as pool:
        answers = {(task, split): pool.submit(saved_answers, task, split, epochs) for split in ("test", "val") for task in DIALOGUES}
        models = {(task, arm, seed): pool.submit(shares, task, arm, seed, epochs) for task in DIALOGUES for arm in ARMS for seed in seeds}
        answers, models = ({k: f.result() for k, f in jobs.items()} for jobs in (answers, models))
    out = report_folder(epochs)
    out.mkdir(parents=True, exist_ok=True)
    plain = {" ".join((*k[:-1], str(k[-1]))): v for found in (answers, models) for k, v in found.items()}
    (out / "exploratory.json").write_text(json.dumps(json.loads(json.dumps(plain), parse_float=lambda v: round(float(v), 4)), indent=1) + "\n")

    one = [{"benchmark": TITLE[task], "difference": r["difference"], "mean": with_interval(r["mean"])} | {f"seed {s}": with_interval(r[str(s)]) for s in seeds}
           | {"over seeds": "[{:.1f}, {:.1f}]".format(*r["over seeds"])} for task in DIALOGUES for r in answers[task, "test"]["seeds"]]
    two = [{"benchmark": TITLE[task], "user turn": r["turn"], "fields": f"{r['fields']:,}"} | {arm: f"{v:.1f}" for arm, v in r["right"].items()}
           | {f"R − {arm}": with_interval(v) for arm, v in r["R minus"].items()} for task in DIALOGUES for r in answers[task, "test"]["new"]]
    mean = lambda task, arm, key: np.mean([models[task, arm, s][key] for s in seeds], 0)
    three = [{"benchmark": TITLE[task], "arm": SHORT[arm]} | {f"write {t}": f"{v:.0f}" for t, v in enumerate(mean(task, arm, "new"), 1)} for task in DIALOGUES for arm in ARMS]
    four = [{"benchmark": TITLE[task]} | {f"write {t}": f"{v:.0f}" for t, v in enumerate(mean(task, "gated_blend", "kept"), 1)}
            | {"left of a vector after these seven": f"{mean(task, 'gated_blend', 'left of a vector after these writes'):.0f}"} for task in DIALOGUES]
    show = lambda rows: table(rows, list(rows[0]))
    (out / "exploratory.md").write_text("\n".join([
        "# Online state tracking with one vector: exploratory numbers" + (f", {epochs} epochs" if epochs != 3 else ""), "",
        ("Built by `python scripts/explore_online.py` after the test scores were known. Nothing here was planned in [DESIGN.md](DESIGN.md), and nothing changes a score or a decision. "
         if epochs == 3 else f"Built by `python scripts/explore_online.py --epochs {epochs}`. The same numbers as [for three epochs](../exploratory.md). Only the interval over seeds was planned before the runs. ") +
        "[exploratory.json](exploratory.json) has the same numbers for single seeds, and those of the first two tables for the development sets.", "",
        "## How much depends on single training runs", "",
        "JGA on the test sets, one arm minus another, in points. Brackets after a value: 95% interval over whole dialogues for these trained models. "
        "*Over seeds*: 95% t interval that treats the three seeds as a sample of possible training runs. Three seeds make it wide.", "", show(one),
        "## New values by user turn", "",
        "Test sets, percent right in the turn in which a field gets its first value. Every field counts once, scored as in the JGA of the benchmark.", "", show(two),
        "## Which share of the vector comes from the latest write", "",
        f"{STREAMS} development dialogues with more than {WRITES} user turns, the first {WRITES} writes after the first turn, mean over the seeds, in percent. The vector that the reader gets is split into what was there "
        "before and what the transformer blocks added in this pass. Only what differs between dialogues counts.", "", show(three),
        "What the gate keeps of the old vector, mean over its 768 coordinates, in percent. The fixed blend keeps 50 at every write and has 0.8 left after seven.", "", show(four)]))
    print(out / "exploratory.md")


if __name__ == "__main__":
    main()
