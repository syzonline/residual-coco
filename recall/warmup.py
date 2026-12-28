"""The shared start of the synthetic tasks: one vector learns to hold several key-value pairs.

    python -m recall.warmup --config configs/recall_static.yaml --seed 17

Trained with one slot and one-vector access, where every carry rule is the same model, so the start favours none of them. It begins
with two records and two possible keys. The key pool doubles up to its full size, and then the next load joins, each time the recent
loss of every current load is below `next_below`. All arms of the seed continue from the last weights in runs/recall/start/seed<seed>/.
Documents are fresh draws from the training pools. Afterwards the start is scored with more slots under every rule (carry.json, validation).

With `own: true` in the config, `--arm` trains a separate start for one arm: the same curriculum, but with the rule of that arm and
all its slot budgets, one drawn for each batch. It goes to runs/recall/start_own/<arm>/seed<seed>/.
"""

import argparse
import json
import time
from collections import deque

import numpy as np
import torch

from checkpoints import DEVICE, autocast
from recall.data import Episode, collate, load_pools, load_rows, lookup, static_document, static_episode
from recall.evaluate import ask
from recall.model import CARRY_ARMS, Method
from recall.runs import build, check_start, facts, load, load_start, method_of, save, start_folder
from train import lr_factor

SHARED = Method("coconut", "state")  # with one slot, any carry rule is this model
RECENT = 10  # batches of one load that its recent loss covers


def draw(rng, pools, keys, values, load, queries=8):
    """One document over the given keys, and questions about up to eight of its records."""
    row = {"keys": rng.choice(keys, load, replace=False).tolist(), "values": rng.choice(values, load, replace=False).tolist()}
    asked = [lookup(pools, row["keys"][i], row["values"][i], "target") for i in rng.permutation(load)[:queries].tolist()]
    return Episode("", "", "train", "static", static_document(pools, row), asked, meta={"load": load})


def recall_by_load(model, tok, cfg, episodes, method, budgets):
    """{load: recall}, or {slots: {load: recall}} for several budgets."""
    pred, _ = ask(model, tok, method, episodes, cfg, list(budgets))
    gold, loads = np.array([e.queries[0].answer[0] for e in episodes]), np.array([e.meta["load"] for e in episodes])
    found = {K: {int(n): round(float((pred[:, 0, b] == gold)[loads == n].mean()), 4) for n in np.unique(loads)} for b, K in enumerate(budgets)}
    return found if len(budgets) > 1 else found[budgets[0]]


def score_carries(cfg, seed, arm, out):
    """What each rule does to the state of the start. In the shared one no transition is trained yet. Needs only the saved weights."""
    model, tok = build(cfg, SHARED, seed)
    load_start(cfg, model, seed, arm)
    model.eval()
    episodes, pools = load_rows("static", "val"), load_pools()
    episodes = [static_episode(pools, r) for r in episodes]
    found = {arm: recall_by_load(model, tok, cfg, episodes, Method(arm, "state", cfg["step_decay_gamma"]), cfg["budgets"]) for arm in CARRY_ARMS}
    (out / "carry.json").write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps(found))


def fit(cfg, seed, method, budgets, out):
    start = cfg["start"]
    model, tok = build(cfg, method, seed)
    markers, params = model.backbone.marker_ids.tolist(), [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=start["lr"], weight_decay=cfg["weight_decay"], fused=DEVICE == "cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, start["updates"], cfg["warmup_frac"], "none"))
    pools, rng = load_pools(), np.random.default_rng([seed, 2])
    keys, values, held_out = np.array(pools["keys"]), np.array(pools["values"]), [static_episode(pools, r) for r in load_rows("static", "val")]
    size, loads, waiting, recent, began = start["keys"], start["loads"][:1], start["loads"][1:], {}, time.time()

    log = open(out / "log.jsonl", "w", buffering=1)
    model.train()
    for update in range(1, start["updates"] + 1):
        n = loads[-1] if rng.random() < 0.5 else int(rng.choice(loads))  # the newest load gets half of the batches or more
        K = int(rng.choice(budgets)) if len(budgets) > 1 else budgets[0]
        episodes, loss = [draw(rng, pools, keys[:size], values, n) for _ in range(start["batch_size"])], 0.0
        for at in range(0, len(episodes), cfg["micro_batch"]):
            batch = collate(episodes[at : at + cfg["micro_batch"]], markers, tok.pad_token_id, DEVICE)
            with autocast(cfg):
                part = model(method, batch, K) / len(episodes)
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        recent.setdefault(n, deque(maxlen=RECENT)).append(loss)
        level = {m: float(np.mean(recent[m])) for m in loads if m in recent}
        entry = {"update": update, "keys": size, "loads": list(loads), "loss": {m: round(v, 3) for m, v in level.items()}}
        if update % 50 == 0:
            log.write(json.dumps(entry | {"seconds": round(time.time() - began, 1)}) + "\n")
        if update % start["validate_every"] == 0 or update == start["updates"]:
            model.eval()
            found = entry | {"recall_by_load": recall_by_load(model, tok, cfg, held_out, method, budgets), "seconds": round(time.time() - began, 1)}
            model.train()
            log.write(json.dumps(found) + "\n")
            print(json.dumps(found), flush=True)
        if len(level) == len(loads) and all(len(recent[m]) == RECENT and v < start["next_below"] for m, v in level.items()):
            if size < len(keys):
                size = min(2 * size, len(keys))
            elif waiting:
                loads.append(waiting.pop(0))
            recent.clear()

    (out / "run.json").write_text(json.dumps(facts(cfg, method, seed, model) | {"final": found}, indent=2))
    save(out / "start.pt", {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=CARRY_ARMS, help="needed if the config has `own: true`, not allowed otherwise")
    args = parser.parse_args()
    cfg, seed, arm = load(args.config), args.seed, args.arm
    if bool(cfg["start"].get("own")) != bool(arm):
        parser.error("--arm belongs to a config with `own: true` in its start")
    method, budgets, out = method_of(cfg, "state", arm) if arm else SHARED, cfg["budgets"] if arm else [1], start_folder(seed, arm)
    torch.backends.cuda.matmul.allow_tf32 = True
    if (out / "start.pt").exists():
        check_start(cfg, seed, arm)
        print(f"{out} is trained")
    else:
        out.mkdir(parents=True, exist_ok=True)
        fit(cfg, seed, method, budgets, out)
    if not (out / "carry.json").exists():
        score_carries(cfg, seed, arm, out)


if __name__ == "__main__":
    main()
