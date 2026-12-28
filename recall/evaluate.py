"""Score a trained run of the restricted-recall study.

    python -m recall.evaluate --config configs/recall_static.yaml --access state --arm residual --seed 17 --split val

Predictions are the most likely token of the whole vocabulary, never restricted to the values of a document. The synthetic tasks
are saved as arrays in runs/.../eval/<split>.npz, in the order of the evaluation file: `<name>.pred` and `<name>.nll`, missing
queries as -1 and nan. Natural text is saved as one JSON line per question and budget.
"""

import argparse
import json
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from checkpoints import DEVICE, autocast
from recall.data import EVENT_STEPS, WORLDS, collate, edit_episode, edit_train_episode, load_pools, load_rows, static_episode, static_train_episode
from recall.model import ACCESS, CARRY_ARMS, map_cache
from recall.runs import budgets_of, folder, load, load_trained


# ----------------------------------------------------------------------------------------------- one-token answers


@torch.no_grad()
def ask(model, tok, method, episodes, cfg, budgets, change=None, alphas=None, trace=None):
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
            memories, last = model.write(method, **batch["write"], budgets=tuple(budgets), alphas=alphas, trace=steps), None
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


def motion(trace, n):
    """Per document and transition: size of s_t and of the update, and the turn from x_t to x_{t+1} in degrees."""
    steps = max(len(s) for _, s in trace)
    out = np.full((n, steps, 3), np.nan, np.float32)
    rms = lambda v: v.float().pow(2).mean(-1).sqrt()
    for rows, parts in trace:
        for t, (s, x, z) in enumerate(parts):
            out[rows, t, 0], out[rows, t, 1] = rms(s).cpu(), rms(z.float() - x.float()).cpu()
            if t + 1 < len(parts):
                out[rows, t, 2] = torch.rad2deg(torch.arccos(F.cosine_similarity(x.float(), parts[t + 1][1].float()).clamp(-1, 1))).cpu()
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
        out["motion"] = motion(trace, len(rows))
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
        for alpha in (0, 1):  # the same state before the event, one other coefficient, and everything after it recomputed
            store(f"alpha{alpha}", target, (), alphas={step: alpha})
    return out


ARRAYS = {"static": static_arrays, "edits": edit_arrays}


# ------------------------------------------------------------------------------------------------------ validation


def training_episodes(cfg, tok):
    build = {"static": static_train_episode, "edits": edit_train_episode}[cfg["task"]]
    pools = load_pools()
    return [build(pools, r) for r in load_rows(cfg["task"], "train", cfg.get("train_subset"))]


def macro(correct, loads, chosen):
    """Mean over loads, each with the same weight."""
    return float(np.mean([correct[loads == n].mean() for n in chosen]))


def validate(model, tok, method, cfg):
    """The score that selects the epoch: uncued recall, or joint success after the edit, at the primary budget. Macro over loads."""
    pools, rows = load_pools(), load_rows(cfg["task"], "val")
    loads, budgets = np.array([r["load"] for r in rows]), budgets_of(cfg, method)
    if cfg["task"] == "static":
        episodes = [static_episode(pools, r) for r in rows]
    else:
        episodes = [edit_episode(pools, r, "target", cfg["primary_step"]) for r in rows]
    pred, nll = ask(model, tok, method, episodes, cfg, budgets)
    gold = np.array([[q.answer[0] for q in e.queries] for e in episodes])[..., None]
    right, at = (pred == gold).all(1), budgets.index(cfg["primary_budget"])
    out = {"score": macro(right[:, at], loads, cfg["primary_loads"]), "nll": macro(nll.mean(1)[:, at], loads, cfg["primary_loads"])}
    out["by_load"] = {int(n): [round(float(right[loads == n, b].mean()), 4) for b in range(len(budgets))] for n in np.unique(loads)}
    if cfg["task"] == "edits":
        out["keep_update"] = [round(macro((pred == gold)[:, i, at], loads, cfg["primary_loads"]), 4) for i in (0, 1)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--access", required=True, choices=list(ACCESS))
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    args = parser.parse_args()
    cfg = load(args.config)
    out = folder(cfg, args.access, args.arm, args.seed) / "eval" / f"{args.split}.npz"
    if out.exists():
        print(f"{out} exists")
        return
    model, tok, method = load_trained(cfg, args.access, args.arm, args.seed)
    arrays = ARRAYS[cfg["task"]](model, tok, method, cfg, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(out)
    print(json.dumps({"written": str(out), "arrays": sorted(arrays)}))


if __name__ == "__main__":
    main()
