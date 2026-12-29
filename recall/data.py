"""Episodes of the restricted-recall study: token pools, the three synthetic tasks, serialization and batching.

    python -m recall.data          # writes records/recall/pools.json and {static,edits,series}/{train,val,test}.jsonl with summary.json,
                                   # and series/train_again.jsonl for recall_series_again
    python -m recall.data fresh    # only writes series/fresh.jsonl, new test documents of the series for the online study

An episode holds what the model receives, in this order: a document, events that arrive at single transitions, and queries that arrive
after the write. Each query is read on its own. Roles, old values and twins are evaluation metadata and never reach the model.
"""

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from itertools import chain

import numpy as np
import torch

from backbone import load_tokenizer
from config import RECORDS, find_model, read_rows, write_rows

FOLDER = RECORDS / "recall"
DATA_SEED = 20261227
TASKS, SPLITS = ("static", "edits", "series"), ("train", "val", "test")  # one random stream for each combination
LOADS, EDIT_LOADS, EVENT_STEPS = (1, 2, 4, 8, 16, 32), (4, 8, 16), (1, 3, 5)
SERIES_LOADS, CHANGES, TRANSITIONS = (6, 8, 16), (1, 2, 3, 5), 5  # six slots have five transitions, and each one can change a fact of its own
HELD_OUT = {"val": 500, "test": 2000, "fresh": 2000}  # source documents per load
FRESH_SEED = 20261230  # of the documents that the online study scores the series on
QUERIES = 4  # independent queries per uncued document, fewer if it has fewer records
WORLDS = ("target", "other", "reaffirm", "twin")
FIXED = {"map": ":", "end": "\n", "head": " Remember", "neutral": " everything", "update": " Update"}  # one GPT-2 token each


@dataclass
class Query:
    role: str
    tokens: list  # ends with the delimiter, so the next token is the first answer token
    answer: list
    meta: dict = field(default_factory=dict)


@dataclass
class Episode:
    episode_id: str
    group_id: str
    split: str
    task: str
    document: list  # without <bot>
    queries: list
    events: dict = field(default_factory=dict)  # transition t -> tokens that arrive right before slot input t
    cue: int = None  # the cued key, already part of the document's first line
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ token pools


def make_pools(tok):
    """Disjoint pools of single tokens that decode to a space and at least three ASCII letters. The id limit skips rare fragments."""
    fixed = {name: tok(text)["input_ids"] for name, text in FIXED.items()}
    assert all(len(ids) == 1 for ids in fixed.values()), fixed
    fixed = {name: ids[0] for name, ids in fixed.items()}
    words = [i for i in range(25000) if re.fullmatch(r" [A-Za-z]{3,}", tok.decode([i])) and i not in fixed.values()]
    order = np.random.default_rng([DATA_SEED, 99]).permutation(words).tolist()
    return {"keys": order[:4096], "values": order[4096:4352], "fillers": order[4352:5376], "fixed": fixed}


def load_pools():
    return json.loads((FOLDER / "pools.json").read_text())


def record(pools, key, value):
    f = pools["fixed"]
    return [key, f["map"], value, f["end"]]


def lookup(pools, key, value, role, **meta):
    """The question for one key. Its wording is the same whatever happened to that key."""
    return Query(role, [key, pools["fixed"]["map"]], [value], {"key": key, **meta})


# --------------------------------------------------------------------------------- task 1: delayed key-value recall


def bindings(rng, pools, load):
    """Unique keys and distinct values, drawn from scratch for every document."""
    return rng.choice(pools["keys"], load, replace=False).tolist(), rng.choice(pools["values"], load, replace=False).tolist()


def unused_values(rng, pools, values, n):
    return rng.choice(np.setdiff1d(pools["values"], values), n, replace=False).tolist()


def static_row(rng, pools, load, target):
    """One source document. `queries` lists record indices, the target first. `blocks` and `fill` build its fixed-length variant."""
    keys, values = bindings(rng, pools, load)
    others = [int(i) for i in rng.permutation(load) if i != target]
    return {
        "load": load, "keys": keys, "values": values, "queries": [target] + others[: QUERIES - 1],
        "new_value": unused_values(rng, pools, values, 1)[0],
        "blocks": np.sort(rng.choice(max(LOADS), load, replace=False)).tolist(),
        "fill": rng.choice(pools["fillers"], 3 * (max(LOADS) - load)).tolist(),
    }


def static_document(pools, row, cue=None, filler=False, values=None):
    """First line, then the records. A cue names a key and never its value. With `filler`, unrelated words fill the space of 32 records."""
    f = pools["fixed"]
    records = [record(pools, k, v) for k, v in zip(row["keys"], values or row["values"])]
    if filler:
        fill = iter(row["fill"])
        spare = {b: [next(fill), next(fill), next(fill), f["end"]] for b in range(max(LOADS)) if b not in set(row["blocks"])}
        records = [spare.get(b) or records[row["blocks"].index(b)] for b in range(max(LOADS))]
    return [f["head"], f["neutral"] if cue is None else row["keys"][cue], f["end"]] + [t for r in records for t in r]


def static_episode(pools, row, condition="uncued", queries=1):
    """Conditions: uncued, cued, wrong_cue (names another key), uncued_filler, cued_filler, twin (the target has another value)."""
    target, values = row["queries"][0], list(row["values"])
    cue = {"cued": target, "cued_filler": target, "wrong_cue": row["queries"][-1]}.get(condition)
    if condition == "twin":
        values[target] = row["new_value"]
    asked = [lookup(pools, row["keys"][i], values[i], "target" if i == target else "other", position=i) for i in row["queries"][:queries]]
    document = static_document(pools, row, cue, condition.endswith("filler"), values)
    return Episode(f"{row['id']}-{condition}", row["id"], row["split"], "static", document, asked, cue=None if cue is None else row["keys"][cue],
                   meta={"load": row["load"], "condition": condition})


def static_train_episode(pools, row):
    """Cued episodes ask for the cued key. Uncued ones ask up to four independent questions about the same write."""
    condition = ("cued" if row["cued"] else "uncued") + ("_filler" if row["filler"] else "")
    return static_episode(pools, row, condition, 1 if row["cued"] else QUERIES)


# -------------------------------------------------------------------------------- task 2: overwrite one binding, keep another


def edit_row(rng, pools, load):
    """One group: A stays, B is edited, C is edited instead in the control world. `twin` is A's value in the twin documents."""
    keys, values = bindings(rng, pools, load)
    a, b, c = rng.permutation(load)[:3].tolist()
    new, twin = unused_values(rng, pools, values, 2)
    return {"load": load, "keys": keys, "values": values, "a": a, "b": b, "c": c, "new": new, "twin": twin}


def edit_episode(pools, row, world, t):
    """Worlds of equal length and syntax. In each one the same two questions are read from one write."""
    values, (a, b, c), f = list(row["values"]), (row["a"], row["b"], row["c"]), pools["fixed"]
    if world == "twin":
        values[a] = row["twin"]
    key, value = {"other": (c, row["new"]), "reaffirm": (b, values[b])}.get(world, (b, row["new"]))
    event = {t: [f["update"]] + record(pools, row["keys"][key], value)}
    final = list(values)
    final[key] = value
    queries = [lookup(pools, row["keys"][i], final[i], role, old=values[i]) for i, role in ((a, "A"), (b, "B"))]
    document = [f["head"], f["neutral"], f["end"]] + [x for k, v in zip(row["keys"], values) for x in record(pools, k, v)]
    return Episode(f"{row['id']}-{world}-t{t}", row["id"], row["split"], "edits", document, queries, event,
                   meta={"load": row["load"], "world": world, "t": t})


def edit_train_episode(pools, row):
    """Asks for the key of the event and for another key, so updated and kept facts are supervised side by side."""
    return edit_episode(pools, row, row["world"], row["t"])


# --------------------------------------------------------------------------------- task 3: several changes in a row


def series_row(rng, pools, load, first):
    """One group. Fact `a` never changes. Transition t can set the fact `changed[t - 1]` to `new[t - 1]`.

    A world with n changes uses the first n of `turns`. So it contains all worlds with fewer changes, and the change at `first` is in each.
    """
    keys, values = bindings(rng, pools, load)
    a, *changed = rng.permutation(load)[: 1 + TRANSITIONS].tolist()
    later = [t for t in (1 + rng.permutation(TRANSITIONS)).tolist() if t != first]
    return {"load": load, "keys": keys, "values": values, "a": a, "changed": changed, "new": unused_values(rng, pools, values, TRANSITIONS),
            "turns": [first, *later]}


def series_episode(pools, row, n, again=False, asked=None):
    """n changes to n facts, or with `again` n changes to one fact, the one whose turn comes last. Both end with the same event.

    Without `asked`, the questions are about fact a and then the facts of transitions 1 to 5, whether they have changed or not.
    """
    turns, final, events = sorted(row["turns"][:n]), list(row["values"]), {}
    for t in turns:
        i = row["changed"][(turns[-1] if again else t) - 1]
        final[i] = row["new"][t - 1]
        events[t] = [pools["fixed"]["update"]] + record(pools, row["keys"][i], final[i])
    queries = [lookup(pools, row["keys"][i], final[i], "kept" if final[i] == row["values"][i] else "changed", old=row["values"][i])
               for i in asked or [row["a"], *row["changed"]]]
    return Episode(f"{row['id']}-{'again' if again else 'several'}{n}", row["id"], row["split"], "series", static_document(pools, row), queries, events,
                   meta={"load": row["load"], "changes": n, "again": again})


def series_train_episode(pools, row):
    """Asks for four facts picked at random. A fact is as likely to be asked for after a change as without one."""
    return series_episode(pools, row, row["n"], row["again"], row["asked"])


TRAIN_EPISODE = {"static": static_train_episode, "edits": edit_train_episode, "series": series_train_episode}


# ------------------------------------------------------------------------------------------------- preparation


def loads_of(task):
    return {"static": LOADS, "edits": EDIT_LOADS, "series": SERIES_LOADS}[task]


def stream(task, split):
    return np.random.default_rng(FRESH_SEED if split == "fresh" else [DATA_SEED, TASKS.index(task), SPLITS.index(split)])


def signature(row):
    return frozenset(zip(row["keys"], row["values"]))


def held_out_rows(task, pools, split, seen):
    """Fixed evaluation groups. The target position and the transition of the first change are balanced. Documents never repeat."""
    rng, rows = stream(task, split), []
    make = {"static": lambda load, i: static_row(rng, pools, load, i % load), "edits": lambda load, i: edit_row(rng, pools, load),
            "series": lambda load, i: series_row(rng, pools, load, 1 + i % TRANSITIONS)}[task]
    for load in loads_of(task):
        for i in range(HELD_OUT[split]):
            while True:
                row = make(load, i)
                if signature(row) not in seen:
                    break
            seen.add(signature(row))
            rows.append({"id": f"{task}-{split}-N{load}-{i:04d}", "split": split, **row})
    return rows


def train_rows(task, pools, n, seen):
    """Loads, cues, lengths, event types and transitions are balanced over the n episodes, which are then shuffled."""
    rng, rows, redrawn, loads = stream(task, "train"), [], 0, loads_of(task)
    for i in range(n):
        load, turn = loads[i % len(loads)], i // len(loads)
        while True:
            if task == "static":
                row = static_row(rng, pools, load, int(rng.integers(load))) | {"cued": turn % 2 == 1, "filler": turn // 2 % 2 == 1}
            elif task == "edits":  # 4 of 5 events change a value. The fifth repeats it, as in the reaffirmation world
                row = edit_row(rng, pools, load) | {"t": EVENT_STEPS[turn % 3], "world": "reaffirm" if turn // 3 % 5 == 4 else "target"}
            else:  # one in four documents with several changes changes the same fact every time
                changes, group = CHANGES[turn % len(CHANGES)], turn // len(CHANGES)
                row = series_row(rng, pools, load, 1 + int(rng.integers(TRANSITIONS))) | {
                    "n": changes, "again": changes > 1 and group % 4 == 3, "asked": rng.permutation(load)[:QUERIES].tolist()}
            if signature(row) not in seen:
                break
            redrawn += 1
        rows.append({"id": f"{task}-train-{i:06d}", "split": "train", **row})
    return [rows[i] for i in rng.permutation(n)], redrawn


def repeated(row):
    """The record that every change of this training document hits, or None if each change hits another one."""
    return row["changed"][max(row["turns"][: row["n"]]) - 1] if row["again"] else None


def more_repeats(rows):
    """The training documents of the series, but in half of them all changes hit one fact, and that fact is always asked for.

    For this, five of nine documents with changes to several facts are switched. Records, values, turns and the order of the documents stay.
    """
    met, out = Counter(), []
    for r in rows:
        if r["n"] > 1 and not r["again"]:
            met[r["load"], r["n"]] += 1
            r = r | {"again": met[r["load"], r["n"]] % 9 < 5}
        if r["again"] and repeated(r) not in r["asked"]:
            r = r | {"asked": [repeated(r), *r["asked"][1:]]}
        out.append(r)
    return out


def share_of_repeats(rows):
    """Percent of the documents whose changes all hit one fact, and percent of all questions that ask for such a fact."""
    asked = sum(repeated(r) in r["asked"] for r in rows if r["again"])
    return [round(100 * n / of, 2) for n, of in ((sum(r["again"] for r in rows), len(rows)), (asked, sum(len(r["asked"]) for r in rows)))]


def prepare(task, pools, tok, n_train=100000):
    seen, held_out = set(), {}
    for split in ("val", "test"):
        held_out[split] = held_out_rows(task, pools, split, seen)
        write_rows(FOLDER / task / f"{split}.jsonl", held_out[split])
    rows, redrawn = train_rows(task, pools, n_train, seen)
    write_rows(FOLDER / task / "train.jsonl", rows)
    episodes = [TRAIN_EPISODE[task](pools, r) for r in rows]
    cells = Counter(tuple(r[k] for k in {"static": ("load", "cued", "filler"), "edits": ("load", "world", "t"), "series": ("load", "n", "again")}[task]) for r in rows)
    summary = {
        "task": task, "data_seed": DATA_SEED, "train_episodes": n_train, "held_out_groups": {s: len(r) for s, r in held_out.items()},
        "train_rows_redrawn_because_held_out": redrawn, "train_cells_smallest_largest": [min(cells.values()), max(cells.values())],
        "train_queries": sum(len(e.queries) for e in episodes), "longest_document": max(len(e.document) for e in episodes),
        "pools": {k: len(v) for k, v in pools.items() if k != "fixed"},
        "examples": [show(e, tok) for e in episodes[:3]],
    }
    if task == "series":
        again = more_repeats(rows)
        write_rows(FOLDER / task / "train_again.jsonl", again)
        summary["repeated_changes_percent_of_documents_and_questions"] = {"train": share_of_repeats(rows), "train_again": share_of_repeats(again)}
    (FOLDER / task / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def prepare_fresh(pools):
    """New test documents of the series. They share no document with any split of the synthetic tasks, and the first change is balanced over the transitions."""
    seen = {signature(r) for task in TASKS for split in SPLITS for r in load_rows(task, split)}
    known = len(seen)
    rows = held_out_rows("series", pools, "fresh", seen)
    write_rows(FOLDER / "series" / "fresh.jsonl", rows)
    first = Counter((r["load"], r["turns"][0]) for r in rows)
    print(json.dumps({"seed": FRESH_SEED, "documents": len(rows), "documents_of_other_splits": known, "different_documents_in_all": len(seen),
                      "smallest_and_largest_cell_of_load_and_first_change": [min(first.values()), max(first.values())]}, indent=2))


def show(episode, tok):
    return {"document": tok.decode(episode.document), "events": {t: tok.decode(e) for t, e in episode.events.items()},
            "queries": [{"asked": tok.decode(q.tokens), "answer": tok.decode(q.answer), "role": q.role} for q in episode.queries]}


def load_rows(task, split, subset=None):
    return read_rows(FOLDER / task / f"{split}.jsonl")[:subset]


# --------------------------------------------------------------------------------------------------- batching


def pad_rows(rows, side, fill, device):
    """Token rows as one tensor and its mask. An empty row is all padding."""
    lengths = np.fromiter(map(len, rows), np.int64, len(rows))
    width = int(lengths.max())
    real = np.arange(width) >= width - lengths[:, None] if side == "left" else np.arange(width) < lengths[:, None]
    ids = np.full(real.shape, fill, np.int64)
    ids[real] = np.fromiter(chain.from_iterable(rows), np.int64, int(lengths.sum()))
    return torch.from_numpy(ids).to(device), torch.from_numpy(real.astype(np.int64)).to(device)


def collate(episodes, marker_ids, pad, device="cpu", answers=True):
    """Everything the writer receives is under "write": the document through <bot> and the events. Queries are separate rows.

    A suffix is <eot>, query, delimiter and, with `answers`, the answer. `answer_mask` marks the answer tokens, which are the only
    supervised ones. Without answers the suffixes are padded on the left, so that decoding starts in the last column of every row.
    `owner` gives the episode of each suffix and `weight` makes every episode count once.
    """
    bot, eot, _ = marker_ids
    document = pad_rows([e.document + [bot] for e in episodes], "left", pad, device)
    steps = sorted({t for e in episodes for t in e.events})
    events = {t: pad_rows([e.events.get(t, []) for e in episodes], "left", pad, device) for t in steps}
    asked = [(i, 1 / len(e.queries), q) for i, e in enumerate(episodes) for q in e.queries]
    return {"write": {"document": document[0], "document_mask": document[1], "events": events}, **read_side(asked, eot, pad, device, answers)}


def read_side(asked, eot, pad, device="cpu", answers=True):
    """What the readers receive, from (row of the memory, weight, query) triples. See collate."""
    suffix, suffix_mask = pad_rows([[eot] + q.tokens + (q.answer if answers else []) for *_, q in asked], "right" if answers else "left", pad, device)
    first_answer = torch.tensor([1 + len(q.tokens) for *_, q in asked], device=device)[:, None]
    return {
        "suffix": suffix, "suffix_mask": suffix_mask,
        "answer_mask": suffix_mask * (torch.arange(suffix.shape[1], device=device) >= first_answer) if answers else None,
        "owner": torch.tensor([row for row, *_ in asked], device=device),
        "weight": torch.tensor([weight for _, weight, _ in asked], device=device),
    }


def main():
    if sys.argv[1:] == ["fresh"]:
        prepare_fresh(load_pools())
        return
    if sys.argv[1:]:
        raise SystemExit(__doc__)
    tok = load_tokenizer(find_model("gpt2"))
    pools = make_pools(tok)
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "pools.json").write_text(json.dumps(pools) + "\n")
    for task in TASKS:
        prepare(task, pools, tok)


if __name__ == "__main__":
    main()
