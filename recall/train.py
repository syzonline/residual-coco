"""Train one arm under one access condition for one seed, from the pretrained GPT-2 or from the shared start of its config.

    python -m recall.train --config configs/recall_static.yaml --access state --arm residual --seed 17

Every arm sees the same episodes in the same order, with the same slot budget in every batch. Outputs go to
runs/recall/<study>/<access>/<arm>/seed<seed>/. Running the same command again resumes after the last finished epoch.
"""

import argparse
import json
import math
import time
from dataclasses import replace

import numpy as np
import torch

from checkpoints import DEVICE, autocast, load_weights
from data import epoch_order
from recall.data import collate
from recall.dialogue import DIALOGUES, read_parts, stream_batch, write_parts
from recall.evaluate import training_episodes, validate
from recall.model import ACCESS, REFERENCES
from recall.runs import build, check_same, facts, folder, load, load_start, method_of, resume_files, save, set_products
from train import lr_factor


def budget_draws(n_batches, budgets, seed, epoch):
    """One slot budget per batch, a balanced shuffle that depends on seed and epoch only. Dialogues have none, their turns decide."""
    if not budgets:
        return [None] * n_batches
    return np.random.default_rng([seed, epoch, 1]).permutation(np.resize(budgets, n_batches)).tolist()


def answer_weight(episodes):
    """What the summed loss of these episodes is divided by: their number for one-token answers, their answer tokens for text."""
    return sum(len(q.answer) / len(e.queries) for e in episodes for q in e.queries)


def micro_batches(chunk, cfg):
    """Slices of a batch that is sorted by document length: at most `micro_batch` episodes and `micro_tokens` padded document tokens."""
    first = 0
    for i, e in enumerate(chunk):
        if i > first and (i - first == cfg["micro_batch"] or (i + 1 - first) * len(e.document) > (cfg.get("micro_tokens") or math.inf)):
            yield chunk[first:i]
            first = i
    yield chunk[first:]


def backward(model, tok, method, chunk, K, cfg):
    """Adds the gradient of one batch and returns its loss, the mean over answer tokens with every episode's questions weighted equally."""
    markers, weight, total = model.backbone.marker_ids.tolist(), answer_weight(chunk), 0.0
    if cfg["task"] in DIALOGUES:
        return backward_stream(model, tok, method, chunk, markers, weight, cfg)
    chunk = sorted(chunk, key=lambda e: len(e.document))  # micro-batches of similar length need less padding
    for part in micro_batches(chunk, cfg):
        batch = collate(part, markers, tok.pad_token_id, DEVICE)
        with autocast(cfg):
            loss = model(method, batch, K) / weight
        loss.backward()
        total += loss.detach()
    return total


def backward_stream(model, tok, method, chunk, markers, weight, cfg):
    """The same for dialogue prefixes of any number of user turns. Every prefix gets exactly its own writes, see `write_turns`.

    The writes run once. The questions are read in parts from detached memories, and the gradient that these collect goes back through all writes.
    """
    total = 0.0
    for prefixes in write_parts(chunk, cfg["write_tokens"]):
        write, asked = stream_batch([[e] for e in prefixes], markers, tok.pad_token_id, DEVICE)
        with autocast(cfg):
            memory = model.write_turns(method, **write)
        held = replace(memory, vectors=memory.vectors.detach().requires_grad_())
        for part in read_parts(asked, markers, tok.pad_token_id, cfg["read_tokens"], DEVICE):
            with autocast(cfg):
                nll, rows = model.answer_nll(held.take(part["owner"]), part)
                loss = (nll * part["weight"][rows]).sum() / weight
            loss.backward()
            total += loss.detach()
        memory.vectors.backward(held.vectors.grad)
    return total


def better(new, old):
    """Validation score, then lower answer NLL, then the earlier epoch."""
    return old is None or (new["score"], -new["nll"]) > (old["score"], -old["nll"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--access", required=True, choices=list(ACCESS))
    parser.add_argument("--arm", required=True, choices=sorted({arm for arms in (*ACCESS.values(), REFERENCES) for arm in arms}))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    cfg = load(args.config, args.seed)
    if args.arm in REFERENCES and cfg["task"] not in DIALOGUES:
        parser.error(f"{args.arm} is only defined for dialogues")
    method, seed, out = method_of(cfg, args.access, args.arm), args.seed, folder(cfg, args.access, args.arm, args.seed)
    check_same(cfg, method, out)
    if (out / "selection.json").exists():
        print(f"{out} is complete")
        return
    out.mkdir(parents=True, exist_ok=True)
    set_products(cfg)

    model, tok = build(cfg, method, seed)
    start = load_start(cfg, model, seed, args.arm)
    params = [p for p in model.parameters() if p.requires_grad]
    episodes = training_episodes(cfg, tok, args.arm)
    n_batches = math.ceil(len(episodes) / cfg["batch_size"])
    total = n_batches * cfg["epochs"]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=DEVICE == "cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total, cfg["warmup_frac"], "none"))
    progress = {"epochs": [], "train_seconds": 0.0}
    states = resume_files(out)
    states[-1].parent.mkdir(parents=True, exist_ok=True)
    for path in [p for p in states if p.exists()][-1:]:
        saved = torch.load(path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved["model"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        progress = saved["progress"]
        print(f"resuming after epoch {len(progress['epochs'])}")
    (out / "run.json").write_text(json.dumps(facts(cfg, method, seed, model) | {"start_sha256": start}, indent=2))
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    log = open(out / "log.jsonl", "a", buffering=1)
    for epoch in range(len(progress["epochs"]), cfg["epochs"]):
        model.train()
        order, draws, began = epoch_order(len(episodes), seed, 0, epoch), budget_draws(n_batches, cfg["budgets"], seed, epoch), time.time()
        for b, K in enumerate(draws):
            batch_loss = backward(model, tok, method, [episodes[i] for i in order[b * cfg["batch_size"] : (b + 1) * cfg["batch_size"]]], K, cfg)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if (b + 1) % 20 == 0 or b + 1 == n_batches:
                entry = {"epoch": epoch + 1, "update": epoch * n_batches + b + 1, "of": total, "K": K, "loss": float(batch_loss), "grad_norm": float(grad_norm)}
                log.write(json.dumps(entry | {"seconds": round(progress["train_seconds"] + time.time() - began, 1)}) + "\n")
        progress["train_seconds"] += time.time() - began

        model.eval()
        result = {"epoch": epoch + 1, **validate(model, tok, method, cfg)}
        torch.cuda.empty_cache()  # validation needs more memory than training, and other runs may share the card
        log.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        best = None
        for earlier in progress["epochs"]:
            best = earlier if better(earlier, best) else best
        weights = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
        if better(result, best):
            save(out / "best.pt", {n: p.cpu() for n, p in weights.items()})
        progress["epochs"].append(result)
        if epoch + 1 < cfg["epochs"] or cfg.get("keep_state"):
            save(states[-1], {"model": weights, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "progress": progress})

    best = None
    for result in progress["epochs"]:
        best = result if better(result, best) else best
    peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else None
    done = {"selected": best, "updates": total, "episodes": len(episodes), "peak_memory_gb": peak, **progress}
    load_weights(model, out / "best.pt")  # the file must be readable before the run counts as finished
    (out / "selection.json").write_text(json.dumps(done, indent=2))
    for path in states[:-1] if cfg.get("keep_state") else states:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
