"""Score a trained run of the restricted-recall study.

    python -m recall.evaluate --config configs/recall_static.yaml --access state --arm residual --seed 17 --split val

Predictions are the most likely token of the whole vocabulary, never restricted to the values of a document. The synthetic tasks
are saved as arrays in runs/.../eval/<split>.npz, in the order of the evaluation file: `<name>.pred` and `<name>.nll`, missing
queries as -1 and nan. Natural text is saved in eval/<split>.jsonl, one line per question with a list over slot budgets. Its test
split also writes eval/pairs.jsonl, the same question under original and edited evidence. Dialogues are saved in eval/<split>.jsonl as
well, one line per user turn and service, with counts of what was written and read in eval/<split>_counts.json. `--split fresh` scores a
run of the series on the new documents of the online study.
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from checkpoints import DEVICE, autocast
from config import write_rows
from recall.data import CHANGES, EVENT_STEPS, TRAIN_EPISODE, TRANSITIONS, WORLDS, collate, edit_episode, load_pools, load_rows, series_episode, static_episode
from recall.dialogue import DIALOGUES, NONE, dialogue_episodes, load_fields, parse_answer, read_parts, score_frame, stream_batch, write_parts
from recall.model import ACCESS, CARRY_ARMS, REFERENCES, map_cache
from recall.runs import budgets_of, folder, load, load_trained
from recall.text import ANSWER_LIMIT, VARIANTS, by_document, exact, f1, text_episode
from rollout import step_alpha


# ----------------------------------------------------------------------------------------------- one-token answers


@torch.no_grad()
def ask(model, tok, method, episodes, cfg, budgets, change=None, alphas=None, trace=None, shared=()):
    """Most likely token and answer NLL, as (episodes, queries, budgets) arrays.

    A batch holds documents of one load and length only. `change(memory)` may replace its memory before any query is read.
    """
    markers, widest, lengths = model.backbone.marker_ids.tolist(), max(len(e.queries) for e in episodes), {}
    for i, e in enumerate(episodes):
        lengths.setdefault((e.meta.get("load"), len(e.document)), []).append(i)
    pred = np.full((len(episodes), widest, len(budgets)), -1, np.int32)
    nll = np.full(pred.shape, np.nan, np.float32)
    for rows in (same[at : at + cfg["eval_batch"]] for same in lengths.values() for at in range(0, len(same), cfg["eval_batch"])):
        batch = collate([episodes[i] for i in rows], markers, tok.pad_token_id, DEVICE, answers=False)
        where = np.array([(i, j) for i in rows for j in range(len(episodes[i].queries))]).T
        gold = torch.tensor([q.answer[0] for i in rows for q in episodes[i].queries], device=DEVICE)
        steps = None if trace is None else []
        with autocast(cfg):
            memories, last = model.write(method, **batch["write"], budgets=tuple(budgets), alphas=alphas, trace=steps, shared=shared), None
            for b, K in enumerate(budgets):
                if memories[K] is not last:
                    last = memories[K]
                    memory = change(last) if change else last
                    logits = model.next_logits(memory.take(batch["owner"]), batch["suffix"], batch["suffix_mask"])
                    best, loss = logits.argmax(-1).cpu().numpy(), F.cross_entropy(logits, gold, reduction="none").cpu().numpy()
                pred[where[0], where[1], b], nll[where[0], where[1], b] = best, loss
        if steps:
            trace.append((rows, steps))
    return pred, nll


def neighbour_memory(memory):
    """Every document gets the memory of the next one in the batch. Under full access only the slots move, the source stays."""
    donor = torch.arange(len(memory.pos), device=memory.pos.device).roll(-1)
    if not memory.slots or len(memory.slots) == memory.mask.shape[1]:
        return replace(memory.take(donor), pos=memory.pos)
    index = torch.tensor(memory.slots, device=memory.pos.device)

    def move(x):
        x = x.clone()
        x[:, :, index] = x[donor][:, :, index]
        return x

    return replace(memory, cache=map_cache(memory.cache, move))


def slots_only(memory):
    return memory.only_slots(memory.slots)


def motion(trace, n, rule):
    """Six numbers per document and slot t, with one more slot than transitions. Missing ones are nan.

    0  size of s_t                                   3  size of the document part of s_t
    1  size of z_t - x_t                             4  size of the document part of the update s_{t+1} - alpha_t s_t
    2  turn from x_t to x_{t+1}, in degrees          5  cosine between the document parts of s_t and s_1

    The document part of a vector is its difference from the mean over the batch. Sizes are root mean squares.
    """
    out = np.full((n, max(len(parts) for _, parts in trace) + 1, 6), np.nan, np.float32)
    rms, part = lambda v: v.float().pow(2).mean(-1).sqrt(), lambda v: v.float() - v.float().mean(0)
    cosine = lambda a, b: F.cosine_similarity(a.float(), b.float(), dim=-1).clamp(-1, 1)
    for rows, parts in trace:
        states = [p[0] for p in parts] + [parts[-1][3]]
        for t, s in enumerate(states):
            out[rows, t, 0], out[rows, t, 3], out[rows, t, 5] = rms(s).cpu(), rms(part(s)).cpu(), cosine(part(s), part(states[0])).cpu()
        for t, (s, x, z, new) in enumerate(parts):
            update = new.float() - step_alpha(rule.carry, t + 1, rule.gamma) * s.float()
            out[rows, t, 1], out[rows, t, 4] = rms(z.float() - x.float()).cpu(), rms(part(update)).cpu()
            if t + 1 < len(parts):
                out[rows, t, 2] = torch.rad2deg(torch.arccos(cosine(x, parts[t + 1][1]))).cpu()
    return out


def static_arrays(model, tok, method, cfg, split):
    pools, rows = load_pools(), load_rows("static", split)
    made = lambda condition, queries=1: [static_episode(pools, r, condition, queries) for r in rows]
    budgets, out, trace = budgets_of(cfg, method), {}, [] if method.arm in CARRY_ARMS else None

    def store(name, episodes, budgets, by=method, **options):
        out[f"{name}.pred"], out[f"{name}.nll"] = ask(model, tok, by, episodes, cfg, budgets, **options)
        out[f"{name}.budgets"] = np.array(budgets)

    plain = made("uncued", 4)
    store("uncued", plain, budgets_of(cfg, method, extrapolate=True), trace=trace)
    if trace:
        out["motion"] = motion(trace, len(rows), method.rule)
    for condition in ("cued", "wrong_cue", "uncued_filler", "cued_filler"):
        store(condition, made(condition), budgets)
    store("twin", made("twin", 2), budgets)
    top, one = [cfg["primary_budget"]], made("uncued")
    if method.arm not in ("direct", "question_only"):  # a memory of the same shape from another document of the same load
        store("swapped", one, top, change=neighbour_memory)
    if method.access == "full" and method.slots:
        store("slots_only", one, budgets, change=slots_only)
    if method.arm in CARRY_ARMS and method.access == "state":
        for other in CARRY_ARMS:
            if other != method.arm:
                store(f"run_as_{other}", one, budgets, by=replace(method, arm=other))
        store("shared", one, budgets, shared=range(1, max(budgets)))  # updates that know nothing about the single document
    return out


def edit_arrays(model, tok, method, cfg, split):
    """(groups, worlds, transitions, roles) for the worlds, with roles A (kept) and B (asked about in every world)."""
    pools, rows, out = load_pools(), load_rows("edits", split), {}
    budget, step = [cfg["primary_budget"]], cfg["primary_step"]

    def store(name, episodes, shape, **options):
        for key, values in zip(("pred", "nll"), ask(model, tok, method, episodes, cfg, budget, **options)):
            out[f"{name}.{key}"] = values[..., 0].reshape(len(rows), *shape, 2)

    store("worlds", [edit_episode(pools, r, w, t) for r in rows for w in WORLDS for t in EVENT_STEPS], (len(WORLDS), len(EVENT_STEPS)))
    target = [edit_episode(pools, r, "target", step) for r in rows]
    store("no_event", [replace(e, events={}) for e in target], ())
    if method.arm != "question_only" and method.arm != "direct":
        store("swapped", target, (), change=neighbour_memory)
    if method.arm in CARRY_ARMS:
        ask(model, tok, method, target, cfg, budget, trace=(trace := []))
        out["motion"] = motion(trace, len(rows), method.rule)
        for alpha in (0, 1):  # the same state before the event, one other coefficient, and everything after it recomputed
            store(f"alpha{alpha}", target, (), alphas={step: alpha})
        rest = [t for t in range(1, budget[0]) if t != step]
        store("carry_rest", target, (), alphas=dict.fromkeys(rest, 1))
        if method.access == "state":  # updates that know nothing about the single document: at the event only, or everywhere else
            store("shared_event", target, (), shared=(step,))
            store("shared_rest", target, (), shared=rest)
    return out


def series_arrays(model, tok, method, cfg, split):
    """(groups, worlds, facts). Fact 0 never changes, fact t can change at transition t.

    `several` has 0, 1, 2, 3 and 5 changes to different facts, `again` has 2, 3 and 5 changes to one fact. The rest are controls on these worlds.
    """
    pools, rows, out, budget = load_pools(), load_rows("series", split), {}, [cfg["primary_budget"]]
    several, every = [series_episode(pools, r, n) for r in rows for n in (0, *CHANGES)], [series_episode(pools, r, TRANSITIONS) for r in rows]

    def store(name, episodes, by=method, **options):
        for key, values in zip(("pred", "nll"), ask(model, tok, by, episodes, cfg, budget, **options)):
            out[f"{name}.{key}"] = values[..., 0].reshape(len(rows), -1, 1 + TRANSITIONS)

    store("several", several)
    store("again", [series_episode(pools, r, n, again=True) for r in rows for n in CHANGES[1:]])
    if method.arm not in ("direct", "question_only"):
        store("swapped", every, change=neighbour_memory)
    if method.arm in CARRY_ARMS:
        for name, n in (("motion", TRANSITIONS), ("motion_one", 1)):
            ask(model, tok, method, [series_episode(pools, r, n) for r in rows], cfg, budget, trace=(trace := []))
            out[name] = motion(trace, len(rows), method.rule)
        for other in ("coconut", "residual"):  # the same weights with the carry of C or R
            if other != method.arm:
                store(f"run_as_{other}", several, by=replace(method, arm=other))
        if method.access == "state":  # with a change at every transition, one update at a time knows nothing about the single document
            for t in range(1, 1 + TRANSITIONS):
                store(f"shared_{t}", every, shared=(t,))
    return out


def fresh_arrays(model, tok, method, cfg):
    """The new documents of the series after five changes, by the two conditions of the online study. Both end with the same event.

    `distinct` changes five facts and asks for every key of the document, in its order, so (groups, largest load) with -1 for missing keys.
    `repeated` changes one fact five times and asks for the untouched fact and for the changed one.
    """
    pools, rows, out = load_pools(), load_rows("series", "fresh"), {}
    worlds = {"distinct": [series_episode(pools, r, TRANSITIONS, asked=list(range(r["load"]))) for r in rows],
              "repeated": [series_episode(pools, r, TRANSITIONS, again=True, asked=[r["a"], r["changed"][-1]]) for r in rows]}
    for name, episodes in worlds.items():
        pred, nll = ask(model, tok, method, episodes, cfg, [cfg["primary_budget"]])
        out[f"{name}.pred"], out[f"{name}.nll"] = pred[..., 0], nll[..., 0]
    return out


ARRAYS = {"static": static_arrays, "edits": edit_arrays, "series": series_arrays}


# --------------------------------------------------------------------------------------------------- natural text


def text_batches(episodes, cfg):
    """Episode indices, similar document lengths together. The limit is on the KV columns that all readers of a batch hold."""
    order, out, rows = sorted(range(len(episodes)), key=lambda i: (len(episodes[i].document), i)), [[]], 0
    for i in order:
        rows += len(episodes[i].queries)
        if out[-1] and (rows > 2 * cfg["eval_batch"] or rows * len(episodes[i].document) > cfg["eval_columns"]):
            out.append([])
            rows = len(episodes[i].queries)
        out[-1].append(i)
    if len(out) > 1 and len(out[-1]) == 1:  # a swapped memory needs a second document
        out[-2] += out.pop()
    return out


@torch.no_grad()
def answer(model, tok, method, rows, cfg, budgets, change=None):
    """Greedy answers of all questions. Each document is written once and its questions branch from that memory.

    Returns one dict per row with lists over budgets: text, em, f1, finished, and the summed NLL of the first reference with its EOS.
    """
    groups, markers, out = by_document(rows), model.backbone.marker_ids.tolist(), {}
    episodes = [text_episode(tok, g) for g in groups]
    for chosen in text_batches(episodes, cfg):
        batch, asked = (collate([episodes[i] for i in chosen], markers, tok.pad_token_id, DEVICE, answers=a) for a in (True, False))
        questions = [r for i in chosen for r in groups[i]]
        found = [{"text": [], "em": [], "f1": [], "finished": [], "nll": []} for _ in questions]
        with autocast(cfg):
            memories = model.write(method, **batch["write"], budgets=tuple(budgets))
            for K in budgets:
                memory = (change(memories[K]) if change else memories[K]).take(batch["owner"])
                nll, row = model.answer_nll(memory, batch)
                total = torch.zeros(len(questions), device=DEVICE).index_add(0, row, nll).tolist()
                ids = model.generate(memory, asked["suffix"], asked["suffix_mask"], ANSWER_LIMIT, tok.eos_token_id, tok.pad_token_id).tolist()
                for q, result, got, loss in zip(questions, found, ids, total):
                    finished = tok.eos_token_id in got
                    text = tok.decode(got[: got.index(tok.eos_token_id)] if finished else got).strip()
                    for key, value in (("text", text), ("em", exact(text, q["answers"])), ("f1", round(f1(text, q["answers"]), 4)),
                                       ("finished", finished), ("nll", round(loss, 4))):
                        result[key].append(value)
        out |= {q["id"]: result for q, result in zip(questions, found)}
    return [out[r["id"]] for r in rows]


def text_rows(model, tok, method, cfg, split):
    """Predictions for every question of a split, and controls: the memory of another document, another carry at test time."""
    rows, budgets, keep = load_rows(cfg["task"], split), budgets_of(cfg, method), ("id", "article", "paragraph", "place", "answer_tokens")
    kinds = {"": answer(model, tok, method, rows, cfg, budgets)}
    if method.arm not in ("direct", "question_only"):
        kinds["swapped_"] = answer(model, tok, method, rows, cfg, [cfg["primary_budget"]], change=neighbour_memory)
    if method.access == "full" and method.slots:
        kinds["slots_only_"] = answer(model, tok, method, rows, cfg, budgets, change=slots_only)
    if method.access == "state" and method.arm in CARRY_ARMS:  # the same weights with the carry of C or R
        for other in ("coconut", "residual"):
            if other != method.arm:
                kinds[f"as_{other}_"] = answer(model, tok, replace(method, arm=other), rows, cfg, [cfg["primary_budget"]])
    return [{k: r[k] for k in keep} | {"budgets": budgets} | {name + k: v for name, found in kinds.items() for k, v in found[i].items()}
            for i, r in enumerate(rows)]


def pair_rows(model, tok, method, cfg):
    """The same question under original and edited evidence, each scored against its own answer and against the other one."""
    rows, budgets, out = load_rows(cfg["task"], "pairs"), budgets_of(cfg, method), []
    worlds = {w: answer(model, tok, method, [r | r[w] | {"answers": [r[w]["answer"]]} for r in rows], cfg, budgets) for w in ("original", "edited")}
    for i, r in enumerate(rows):
        old = [exact(text, [r["original"]["answer"]]) for text in worlds["edited"][i]["text"]]
        out.append({"id": r["id"], "article": r["article"], "entity_type": r["entity_type"], "budgets": budgets, "old_under_edit": old}
                   | {w: {k: found[i][k] for k in ("text", "em", "f1")} | {"answer": r[w]["answer"]} for w, found in worlds.items()})
    return out


# ------------------------------------------------------------------------------------------------------ dialogues


def written_together(dialogues, method, cfg):
    """Batches of the writer: `eval_batch` dialogues, the ones with most turns first. The references write every user turn on its own."""
    if method.arm in REFERENCES:
        return [[[e] for e in part] for part in write_parts([e for d in dialogues for e in d], cfg["eval_columns"])]
    order = sorted(dialogues, key=len, reverse=True)
    return [order[at : at + cfg["eval_batch"]] for at in range(0, len(order), cfg["eval_batch"])]


@torch.no_grad()
def stream_answers(model, tok, method, dialogues, cfg):
    """Greedy answers to every question of whole dialogues, each a list of the episodes of its user turns. A dialogue is written once.

    Returns {(dialogue, turn, service, field): (text, whether it ended, summed NLL of the training answer with its EOS)} and counts.
    """
    markers, pad, eos, found = model.backbone.marker_ids.tolist(), tok.pad_token_id, tok.eos_token_id, {}
    counts, words = Counter(dialogues=len(dialogues)), {}

    def text(ids):  # most answers are the same few, so each one is decoded once
        key = tuple(ids[: ids.index(eos)] if eos in ids else ids)
        if key not in words:
            words[key] = tok.decode(list(key))
        return words[key], eos in ids

    for batch in written_together(dialogues, method, cfg):
        write, asked = stream_batch(batch, markers, pad, DEVICE)
        nlls, answers = [0.0] * len(asked), [None] * len(asked)
        with autocast(cfg):
            memory = model.write_turns(method, **write)
            for part in read_parts(asked, markers, pad, cfg["eval_columns"], DEVICE):
                nll, row = model.answer_nll(memory.take(part["owner"]), part)
                for i, loss in zip(part["rows"], torch.zeros(len(part["rows"]), device=DEVICE).index_add(0, row, nll).tolist()):
                    nlls[i] = loss
            for part in read_parts(asked, markers, pad, cfg["eval_columns"], DEVICE, answers=False):
                ids = model.generate(memory.take(part["owner"]), part["suffix"], part["suffix_mask"], ANSWER_LIMIT, eos, pad).tolist()
                for i, got in zip(part["rows"], ids):
                    answers[i] = text(got)
        for (_, e, q), (answer, ended), nll in zip(asked, answers, nlls):
            found[e.group_id, e.meta["turn"], q.meta["service"], q.role] = (answer, ended, nll)
        first_tokens, later = int(write["document_mask"].sum()), len(memory.pos) - len(write["turns"])
        event_tokens = sum(int(mask.sum()) for _, mask in write["events"].values())  # every later write also gets the memory, and RMT-1 gets it twice
        if method.arm in REFERENCES:  # every write is a first one here. Those of later user turns are counted like the later writes of the others
            late = [len(e.document) for (e,) in batch if e.meta["turn"]]
            later, event_tokens, first_tokens = len(late), sum(late), first_tokens - sum(late) - len(late)
        counts.update(writes=len(memory.pos), first_write_tokens=first_tokens, later_writes=later, event_tokens=event_tokens,
                      later_write_tokens=event_tokens + later * (2 if method.arm == "online_rmt" else 1), questions=len(asked),
                      answer_tokens=sum(len(q.answer) for *_, q in asked))
    return found, dict(counts)


def stream_rows(model, tok, method, cfg, split, subset=None):
    """One row per user turn and service: the answers that are not `none`, the joint score and what went wrong in decoding. And the counts."""
    task = cfg["task"]
    rows, fields = load_rows(task, split, subset), load_fields(task)
    found, counts = stream_answers(model, tok, method, dialogue_episodes(tok, task, rows, fields, method.arm), cfg)
    out = []
    for row in rows:
        for turn in row["turns"]:
            for service, gold in turn["frames"].items():
                about = fields[split][service]
                raw = {f: found[row["id"], turn["index"], service, f] for f in about["questions"]}
                predicted = {f: value for f, (text, *_) in raw.items() if (value := parse_answer(task, text)) != NONE}
                joint, each = score_frame(task, about, gold, predicted)
                out.append({"dialogue": row["id"], "turn": turn["index"], "service": service, "joint": round(joint, 6), "predicted": predicted,
                            "active_right": round(sum(each[f] for f in gold) / len(gold), 6) if gold else None,
                            "cut": [f for f, (_, ended, _) in raw.items() if not ended], "malformed": [f for f, (text, *_) in raw.items() if not text.strip() or "\n" in text],
                            "nll": round(sum(nll for *_, nll in raw.values()), 4)})
    counts |= {"cut_answers": sum(len(r["cut"]) for r in out), "malformed_answers": sum(len(r["malformed"]) for r in out)}
    return out, counts


def stream_score(out, counts):
    """The numbers that choose the epoch: joint goal accuracy over all frames, then the NLL per answer token. The rest is only reported."""
    active = [r["active_right"] for r in out if r["active_right"] is not None]
    return {"score": float(np.mean([r["joint"] for r in out])), "nll": sum(r["nll"] for r in out) / counts["answer_tokens"], "active_right": float(np.mean(active)),
            "cut": counts["cut_answers"], "malformed": counts["malformed_answers"]}


# ----------------------------------------------------------------------------------------------------------- cost


@torch.no_grad()
def costs(model, tok, method, cfg, documents=30, warmup=5):
    """What one document costs at the primary budget: size of the memory, forward passes, and the time to write it and to read it with
    one and with four questions. Median over single documents of the highest primary load. Run it on a GPU that does nothing else."""
    rows, pools = load_rows(cfg["task"], "val"), None if cfg["task"] in VARIANTS else load_pools()
    largest = max(cfg.get("primary_loads", [0]))
    if cfg["task"] == "static":
        episodes = [static_episode(pools, r, "uncued", 4) for r in rows if r["load"] == largest][:documents]
    elif cfg["task"] == "edits":
        episodes = [edit_episode(pools, r, "target", cfg["primary_step"]) for r in rows if r["load"] == largest][:documents]
    elif cfg["task"] == "series":
        episodes = [series_episode(pools, r, TRANSITIONS) for r in rows if r["load"] == largest][:documents]
    else:
        episodes = [text_episode(tok, [r]) for r in rows[:documents]]
    markers, K, run, calls, out = model.backbone.marker_ids.tolist(), cfg["primary_budget"], model.backbone.run, [], []
    model.backbone.run = lambda *args: calls.append(1) or run(*args)

    def timed(work):
        before = len(calls)
        torch.cuda.synchronize() if DEVICE == "cuda" else None
        began = time.perf_counter()
        result = work()
        torch.cuda.synchronize() if DEVICE == "cuda" else None
        return result, 1000 * (time.perf_counter() - began), len(calls) - before

    for e in episodes:
        first = replace(e, queries=e.queries[:1])
        batch = collate([first], markers, tok.pad_token_id, DEVICE, answers=False)
        with autocast(cfg):
            memory, write_ms, write_passes = timed(lambda: model.write(method, **batch["write"], budgets=(K,))[K])
            _, read_ms, read_passes = timed(lambda: model.next_logits(memory, batch["suffix"], batch["suffix_mask"]))
            four = torch.zeros(4, dtype=torch.long, device=DEVICE)
            _, four_ms, _ = timed(lambda: model.next_logits(memory.take(four), batch["suffix"][four], batch["suffix_mask"][four]))
        dtype = str((memory.vectors if memory.vectors is not None else memory.cache[0][0]).dtype).removeprefix("torch.") if memory.size()["memory_elements"] else None
        out.append({"document_tokens": len(e.document) + 1, "query_tokens": len(first.queries[0].tokens) + 1, **memory.size(), "write_passes": write_passes,
                    "read_passes": read_passes, "write_ms": write_ms, "read_ms": read_ms, "read_ms_per_query_of_four": four_ms / 4, "dtype": dtype})
    del model.backbone.run
    kept = out[warmup:]
    return {k: kept[0][k] if k == "dtype" else float(np.median([r[k] for r in kept])) for k in kept[0]} | {
        "documents": len(kept), "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu", "precision": cfg["precision"]}


# ------------------------------------------------------------------------------------------------------ validation


def training_episodes(cfg, tok, arm=None):
    rows = load_rows(cfg["task"], cfg.get("train_split", "train"), cfg.get("train_subset"))
    if cfg["task"] in DIALOGUES:  # one episode per user turn
        return [e for dialogue in dialogue_episodes(tok, cfg["task"], rows, load_fields(cfg["task"]), arm) for e in dialogue]
    if cfg["task"] in VARIANTS:
        return [text_episode(tok, [r]) for r in rows]
    pools = load_pools()
    return [TRAIN_EPISODE[cfg["task"]](pools, r) for r in rows]


def macro(correct, loads, chosen):
    """Mean over loads, each with the same weight."""
    return float(np.mean([correct[loads == n].mean() for n in chosen]))


def validate(model, tok, method, cfg):
    """The score that selects the epoch, at the primary budget: exact match on text, otherwise the mean over loads of uncued recall
    or of joint success after an edit. With several changes, the mean over their number of getting fact a and the first change right.
    There, `again` is reported beside the score: both facts right, and the last value alone, after five changes to one fact.
    Dialogues are scored by joint goal accuracy."""
    if cfg["task"] in DIALOGUES:
        return stream_score(*stream_rows(model, tok, method, cfg, "val"))
    if cfg["task"] in VARIANTS:
        rows = load_rows(cfg["task"], "val")
        found = answer(model, tok, method, rows, cfg, [cfg["primary_budget"]])
        tokens = sum(r["answer_tokens"] + 1 for r in rows)  # with EOS
        return {"score": float(np.mean([f["em"][0] for f in found])), "nll": sum(f["nll"][0] for f in found) / tokens,
                "f1": float(np.mean([f["f1"][0] for f in found]))}
    pools, rows = load_pools(), load_rows(cfg["task"], "val")
    loads, budgets = np.array([r["load"] for r in rows]), budgets_of(cfg, method)
    if cfg["task"] == "static":
        episodes = [static_episode(pools, r) for r in rows]
    elif cfg["task"] == "edits":
        episodes = [edit_episode(pools, r, "target", cfg["primary_step"]) for r in rows]
    else:
        episodes = [series_episode(pools, r, n, asked=[r["a"], r["changed"][r["turns"][0] - 1]]) for n in CHANGES for r in rows]
        loads = np.tile(loads, len(CHANGES))
    pred, nll = ask(model, tok, method, episodes, cfg, budgets)
    gold = np.array([[q.answer[0] for q in e.queries] for e in episodes])[..., None]
    right, at = (pred == gold).all(1), budgets.index(cfg["primary_budget"])
    out = {"score": macro(right[:, at], loads, cfg["primary_loads"]), "nll": macro(nll.mean(1)[:, at], loads, cfg["primary_loads"])}
    out["by_load"] = {int(n): [round(float(right[loads == n, b].mean()), 4) for b in range(len(budgets))] for n in np.unique(loads)}
    if cfg["task"] != "static":
        out["keep_update"] = [round(macro((pred == gold)[:, i, at], loads, cfg["primary_loads"]), 4) for i in (0, 1)]
    if cfg["task"] == "series":
        out["by_changes"] = {n: round(macro(r, loads[: len(rows)], cfg["primary_loads"]), 4) for n, r in zip(CHANGES, np.split(right[:, at], len(CHANGES)))}
        episodes = [series_episode(pools, r, TRANSITIONS, again=True, asked=[r["a"], r["changed"][-1]]) for r in rows]
        right = ask(model, tok, method, episodes, cfg, [cfg["primary_budget"]])[0][..., 0] == [[q.answer[0] for q in e.queries] for e in episodes]
        out["again"] = [round(macro(r, loads[: len(rows)], cfg["primary_loads"]), 4) for r in (right.all(1), right[:, 1])]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--access", required=True, choices=list(ACCESS))
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", required=True, choices=["val", "test", "fresh", "cost"], help="cost measures time and memory instead")
    args = parser.parse_args()
    cfg = load(args.config, args.seed)
    natural, stream = cfg["task"] in VARIANTS, cfg["task"] in DIALOGUES
    if args.split == "fresh" and cfg["task"] != "series" or args.split == "cost" and stream:
        parser.error(f"--split {args.split} is not defined for the task {cfg['task']}")
    kind = "json" if args.split == "cost" else "jsonl" if natural or stream else "npz"
    out = folder(cfg, args.access, args.arm, args.seed) / "eval" / f"{args.split}.{kind}"
    if out.exists():
        print(f"{out} exists")
        return
    model, tok, method = load_trained(cfg, args.access, args.arm, args.seed)
    if args.split == "cost":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(costs(model, tok, method, cfg), indent=2) + "\n")
        print(out.read_text())
        return
    if natural:
        if args.split == "test":
            write_rows(out.with_name("pairs.jsonl"), pair_rows(model, tok, method, cfg))
        write_rows(out, text_rows(model, tok, method, cfg, args.split))
        print(json.dumps({"written": str(out)}))
        return
    if stream:
        rows, counts = stream_rows(model, tok, method, cfg, args.split)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_name(f"{args.split}_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        write_rows(out, rows)
        print(json.dumps({"written": str(out)} | stream_score(rows, counts) | counts))
        return
    arrays = fresh_arrays(model, tok, method, cfg) if args.split == "fresh" else ARRAYS[cfg["task"]](model, tok, method, cfg, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(out)
    print(json.dumps({"written": str(out), "arrays": sorted(arrays)}))


if __name__ == "__main__":
    main()
