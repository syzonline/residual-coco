"""Score a trained run. Greedy decoding, every example counted, one JSONL file per condition.

    python evaluate.py --config configs/gsm_main.yaml --arm residual --seed 17 --split test --suite core cross

Suites
    core      the arm's own rule at its trained budget (explicit CoT decoding for `warmup`)
    cross     other boundary rules at fixed weights, including the C/R two-by-two table
    step_cross  the four rules between C and R at fixed weights, for each arm trained with one of them
    horizon   the arm's own rule at every inference budget in the config
    controls  position-preserving replacements: replay x_1, and inputs from a different question
    per_slot  the same slot by slot: another question's input in slot t only, or x_t repeated in every later slot
    refine    Wang et al. eq. 3 on the Coconut checkpoint; alpha is chosen on val and reused on test
    cost      synchronized latency and memory, no diagnostic hooks. Run it with nothing else on the GPU

With --missing, conditions whose file already covers the split are skipped.
"""

import argparse
import json
import sys
import time
from dataclasses import replace

import torch

from checkpoints import DEVICE, autocast, load_trained, rule_for
from config import covers, is_pruned, load_config, read_rows, run_dir, trained_budget, write_rows
from data import collate, encode, load_records, score
from rollout import RULES

CROSS = {
    "coconut": ["coconut", "residual", "magnitude", "direction"],
    "residual": ["coconut", "residual", "magnitude", "direction", "residual_first_short"],
    "magnitude": ["magnitude", "fixed_magnitude"],
}
STEP_ARMS = ("coconut", "residual", "residual_first", "residual_step_decay")  # alpha_t = 0, 1, 1[t = 1], gamma^(t-1)


def length_sorted(items):
    return sorted(range(len(items)), key=lambda i: (len(items[i]["question"]), i))


def derangement(items):
    """Fixed donor per example: swap neighbours in prompt-length order, with a 3-cycle if n is odd."""
    order = length_sorted(items)
    donor = [0] * len(order)
    pairs_end = len(order) - 3 * (len(order) % 2)
    for i in range(0, pairs_end, 2):
        a, b = order[i], order[i + 1]
        donor[a], donor[b] = b, a
    if len(order) % 2:
        a, b, c = order[-3:]
        donor[a], donor[b], donor[c] = b, c, a
    return donor


def applies(control, K):
    """swap_t needs a slot t, and hold_t a slot after t."""
    kind, _, t = control.partition("_")
    return int(t) <= K if kind == "swap" else int(t) < K


def replaced_inputs(control, own, other):
    """Slot inputs (B, K, d) of a control: `swap` takes another question's, `swap_t` does so in slot t only, and
    `hold_t` keeps the run's own up to slot t and repeats x_t afterwards."""
    kind, _, t = control.partition("_")
    if not t:
        return other
    x, t = own.clone(), int(t)
    if kind == "swap":
        x[:, t - 1] = other[:, t - 1]
    else:
        x[:, t:] = own[:, t - 1 : t]
    return x


def answer_nll(model, st, batch, scored="score_mask"):
    """Summed -log p of the answer text per example, with the delimiter supplied. Consumes `st`.

    scored="loss_mask" covers every supervised token instead, including the steps a stage keeps.
    """
    values, rows = model.suffix_nll(st, batch["suffix_ids"], batch["suffix_mask"], batch[scored])
    return torch.zeros(len(batch["suffix_ids"]), device=values.device).index_add(0, rows, values)


def decode_rows(model, tok, st, records, max_new_tokens):
    """Greedy continuation and score of each row. Consumes `st`."""
    rows = []
    for record, ids in zip(records, model.generate(st, max_new_tokens, tok.eos_token_id, tok.pad_token_id).tolist()):
        finished = tok.eos_token_id in ids
        ids = ids[: ids.index(tok.eos_token_id)] if finished else ids
        text = tok.decode(ids)
        row = {"id": record["id"], "source_id": record["source_id"], "gold": record["answer"], "text": text}
        row |= score(text, finished, record["answer"])
        row["new_tokens"] = len(ids) + finished
        rows.append(row)
    return rows


@torch.no_grad()
def run_condition(model, tok, records, items, cfg, rule, K, control=None, cot=False):
    """One row per example. `control` replaces the slot inputs but keeps prompt, positions and K."""
    marker_ids = model.backbone.marker_ids.tolist()
    order, donor = length_sorted(items), derangement(items)
    groups = [order[i : i + cfg["eval_batch"]] for i in range(0, len(order), cfg["eval_batch"])]
    batches = [collate([items[i] for i in g], "all", marker_ids, tok.pad_token_id, DEVICE) for g in groups]

    trajectories = [None] * len(items)  # intact x_1..x_K of every question, needed by every control but replay
    if control not in (None, "replay"):
        for group, batch in zip(groups, batches):
            with autocast(cfg):
                st = model.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule, record=True)
            for row, i in enumerate(group):
                trajectories[i] = torch.stack([x[row] for _, x, _ in st.trace])

    rows = []
    for group, batch in zip(groups, batches):
        with autocast(cfg):
            st, inputs = model.start(batch["prompt_ids"], batch["prompt_mask"]), None
            if control == "replay":
                inputs = [model.read(st, rule)] * K
            elif control:
                own, other = (torch.stack([trajectories[i] for i in g]) for g in (group, [donor[i] for i in group]))
                inputs = replaced_inputs(control, own, other).unbind(1)
            model.continue_slots(st, K, rule, inputs)
            nll = [None] * len(group) if cot else answer_nll(model, st.fork(), batch).tolist()
            limit = cfg["max_new_tokens"]["cot" if cot else "answer"]
            scored = decode_rows(model, tok, st, [records[i] for i in group], limit)
        for i, row, value in zip(group, scored, nll):
            row |= {"K": K, "nll": value}
            if control and control.startswith("swap"):
                row["donor_id"] = records[donor[i]]["id"]
            rows.append(row)
    return rows


def summarize(rows):
    n = len(rows)
    out = {"n": n, "em": sum(r["correct"] for r in rows) / n}
    out |= {k: sum(r["status"] == k for r in rows) / n for k in ("malformed", "truncated")}
    if rows[0]["nll"] is not None:
        out["nll"] = sum(r["nll"] for r in rows) / n
    return out


def chosen_alpha(cfg, seed):
    """Validation choice: highest EM, then lowest NLL, then the smallest alpha."""
    folder = run_dir(cfg, "coconut", seed) / "eval" / "val"
    scores = {a: summarize(read_rows(folder / f"refine_{a}.jsonl")) for a in cfg["refine_alphas"]}
    return max(scores, key=lambda a: (scores[a]["em"], -scores[a]["nll"], -a))


def suite_conditions(cfg, arm, seed, split, suite):
    """(file name, rule, K, control) for one suite."""
    own, K = rule_for(cfg, arm, seed), trained_budget(cfg, arm)
    if suite == "core":
        return [("core", own, K, None)]
    if suite == "cross":
        return [(f"rule_{name}", rule_for(cfg, name, seed), K, None) for name in CROSS.get(arm, [])]
    if suite == "step_cross":
        return [(f"rule_{name}", rule_for(cfg, name, seed), K, None) for name in STEP_ARMS if arm in STEP_ARMS]
    if suite == "horizon":
        return [(f"K{k}", own, k, None) for k in cfg["horizons"]]
    if suite == "controls":
        return [(name, own, K, name) for name in ("replay", "swap")] if K else []
    if suite == "per_slot":  # hold_1 would be replay, and hold_K the intact run
        names = [f"swap_{t}" for t in range(1, K + 1)] + [f"hold_{t}" for t in range(2, K)]
        return [(name, own, K, name) for name in names]
    if suite == "refine" and arm == "coconut":
        alphas = cfg["refine_alphas"] if split == "val" else [chosen_alpha(cfg, seed)]
        return [(f"refine_{a}", replace(RULES["coconut"], read="refine", alpha=a), K, None) for a in alphas]
    return []


def missing_suites(cfg, arm, seed, split, suites):
    """Files of these suites that are absent or do not cover the whole split."""
    folder, missing = run_dir(cfg, arm, seed) / "eval" / split, []
    ids = [r["id"] for r in load_records(cfg["dataset"], split)]
    for suite in suites:
        if suite == "cost":
            missing += [] if (folder / "cost.json").exists() else ["cost.json"]
            continue
        names = [name for name, *_ in suite_conditions(cfg, arm, seed, split, suite)]
        missing += [f"{name}.jsonl" for name in names if not covers(folder / f"{name}.jsonl", ids)]
    return missing


@torch.no_grad()
def measure_cost(model, tok, items, cfg, rule, K, cot, batch_size, n_batches=16, warm=3):
    """End-to-end time from prompt ids on the device to decoded ids: prefill, slots and greedy decoding."""
    marker_ids, limit = model.backbone.marker_ids.tolist(), cfg["max_new_tokens"]["cot" if cot else "answer"]
    sync = torch.cuda.synchronize if DEVICE == "cuda" else lambda: None
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds, prompt_tokens, new_tokens, count = [], 0, 0, 0
    for b in range(warm + n_batches):
        chunk = [items[(b * batch_size + j) % len(items)] for j in range(batch_size)]
        batch = collate(chunk, "all", marker_ids, tok.pad_token_id, DEVICE)
        sync()
        began = time.perf_counter()
        with autocast(cfg):
            st = model.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule)
            out = model.generate(st, limit, tok.eos_token_id, tok.pad_token_id)
        sync()
        if b >= warm:
            seconds.append(time.perf_counter() - began)
            prompt_tokens += int(batch["prompt_mask"].sum())
            eos = (out == tok.eos_token_id).long()
            new_tokens += int((eos.cumsum(1) - eos == 0).sum())  # up to and including the first EOS
            count += batch_size
    return {
        "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu",
        "batch_size": batch_size,
        "ms_per_example": 1000 * sum(seconds) / count,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else None,
        "processed_positions_per_example": (prompt_tokens + new_tokens) / count + K + 1,
        "new_tokens_per_example": new_tokens / count,
        "latent_slots": K,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", required=True, choices=list(RULES))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    suites = ["core", "cross", "step_cross", "horizon", "controls", "per_slot", "refine", "cost"]
    parser.add_argument("--suite", nargs="+", required=True, choices=suites)
    parser.add_argument("--missing", action="store_true", help="skip conditions that are already complete")
    args = parser.parse_args()
    cfg, arm, seed = load_config(args.config), args.arm, args.seed
    if is_pruned(run_dir(cfg, arm, seed)):
        missing = missing_suites(cfg, arm, seed, args.split, args.suite)
        sys.exit(f"weights were deleted, cannot create {missing}" if missing else 0)
    todo = missing_suites(cfg, arm, seed, args.split, args.suite) if args.missing else None
    if todo == []:
        print("already complete")
        return
    model, tok = load_trained(cfg, arm, seed)
    records = load_records(cfg["dataset"], args.split)
    items = encode(records, tok)
    cot = arm == "warmup"
    folder = run_dir(cfg, arm, seed) / "eval" / args.split

    for suite in args.suite:
        if suite == "cost" and (todo is None or "cost.json" in todo):
            rule, K = rule_for(cfg, arm, seed), trained_budget(cfg, arm)
            costs = [measure_cost(model, tok, items, cfg, rule, K, cot, size) for size in (1, 32)]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "cost.json").write_text(json.dumps(costs, indent=2))
            print("cost", json.dumps(costs))
        for name, rule, K, control in suite_conditions(cfg, arm, seed, args.split, suite):
            if todo is not None and f"{name}.jsonl" not in todo:
                continue
            rows = run_condition(model, tok, records, items, cfg, rule, K, control, cot)
            write_rows(folder / f"{name}.jsonl", rows, arm=arm, seed=seed, split=args.split, condition=name)
            print(name, json.dumps(summarize(rows)), flush=True)


if __name__ == "__main__":
    main()
