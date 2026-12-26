"""Mechanism measurements on fixed subsets. Hooks and extra passes stay out of the timed runs.

    python diagnostics.py --config configs/gsm_main.yaml --arm residual --seed 17 --probe trace transition gradient

Probes
    trace       per-slot scale, direction and motion, paired with answer NLL after stopping at each budget
    transition  replace the carry once, at transition 3 of 6, from one shared state and history
    gradient    answer-NLL gradients at every slot with and without the explicit skip, and local VJPs
    schedule    median length ratio per step on training examples, for the fixed_magnitude arm
    slots       loss of the last stage's own text with intact, swapped, random and no slot inputs, all of val
"""

import argparse
import json
import random
import sys

import torch

from checkpoints import DEVICE, autocast, load_trained, rule_for
from config import arm_stages, covers, is_pruned, load_config, run_dir, trained_budget, write_rows
from data import SUBSET_SEED, collate, encode, load_records
from evaluate import answer_nll, decode_rows, derangement, length_sorted
from rollout import RULES, carry_vector, length_ratio, next_state

BRANCHES = ("coconut", "magnitude", "direction", "residual")


def degrees(u, v):
    """Angle per row. Stable for small angles, unlike arccos of the cosine."""
    u, v = u / u.norm(dim=-1, keepdim=True), v / v.norm(dim=-1, keepdim=True)
    return torch.rad2deg(2 * torch.atan2((u - v).norm(dim=-1), (u + v).norm(dim=-1)))


def slot_metrics(rule, epsilon, t, s, x, delta, x_next, s_next):
    """Per-row measurements of slot t and its net update. x_next and s_next are None after the last slot."""
    carry = carry_vector(rule.carry, s, x, t, rule.schedule)
    u = carry / carry.norm(dim=-1, keepdim=True)
    orthogonal = delta - u * (u * delta).sum(-1, keepdim=True)
    out = {
        "rms_s": s.pow(2).mean(-1).sqrt(),
        "a": length_ratio(s, x)[:, 0],
        "cos_s_x": torch.cosine_similarity(s, x, dim=-1),
        "delta_norm": delta.norm(dim=-1),
        "q": orthogonal.norm(dim=-1) / carry.norm(dim=-1),
        "epsilon_share": epsilon / s.pow(2).mean(-1),  # departure of N from exact scale invariance
    }
    if x_next is not None:
        out["read_turn_deg"] = degrees(x, x_next)  # what the model reads
        out["state_turn_deg"] = degrees(s, s_next)  # the raw state, without the gain
    return out


@torch.no_grad()
def trace(model, batch, cfg, rule):
    """One row per example and slot up to the longest horizon, plus NLL at each listed budget."""
    horizons, last = set(cfg["horizons"]), max(cfg["horizons"])
    norm = model.backbone.final_norm
    epsilon = getattr(norm, "variance_epsilon", None) or norm.eps
    st = model.start(batch["prompt_ids"], batch["prompt_mask"])
    nll = {0: answer_nll(model, st.fork(), batch)}
    while True:
        model.consume(st, rule, record=True)
        if st.t in horizons:
            nll[st.t] = answer_nll(model, st.fork(), batch)
        if st.t == last:
            break
        model.advance(st, rule)
    rows = [[{"t": 0, "nll": nll[0][i].item()}] for i in range(len(batch["prompt_ids"]))]
    first = batch["prompt_mask"].sum(1)  # position of slot 1
    for t, (s, x, z) in enumerate(st.trace, start=1):
        s_next, x_next = st.trace[t][:2] if t < last else (None, None)
        delta = z - x - model.backbone.added(first + t - 1)
        columns = {k: v.tolist() for k, v in slot_metrics(rule, epsilon, t, s, x, delta, x_next, s_next).items()}
        for i, row in enumerate(rows):
            row.append({"t": t} | {k: v[i] for k, v in columns.items()})
            if t in nll:
                row[-1]["nll"] = nll[t][i].item()
    return rows


@torch.no_grad()
def transition(model, tok, records, batch, cfg, rule, K, at=3):
    """Branch from identical s_t, x_t, z_t and history. Change only b_t, then resume the native rule."""
    trunk = model.start(batch["prompt_ids"], batch["prompt_mask"])
    model.continue_slots(trunk, at, rule)
    branches = {"native": rule} | {name: RULES[name] for name in BRANCHES}
    reads, out = {}, [[] for _ in records]
    for name, first in branches.items():
        st = trunk.fork()
        model.advance(st, first)
        reads[name] = model.backbone.norm(st.s)
        model.continue_slots(st, K, rule)
        nll = answer_nll(model, st.fork(), batch).tolist()
        turn = degrees(reads["native"], reads[name]).tolist()
        change = ((reads[name] - reads["native"]).norm(dim=-1) / reads["native"].norm(dim=-1)).tolist()
        scored = decode_rows(model, tok, st, records, cfg["dataset"], cfg["max_new_tokens"]["answer"])
        for i, row in enumerate(scored):
            extra = {"branch": name, "at": at, "nll": nll[i], "next_read_turn_deg": turn[i]}
            out[i].append(row | extra | {"next_read_change": change[i]})
    return out


def answer_gradients(model, batch, rule, K):
    """Per-example gradient norms of the answer NLL at every s_t and x_t, through intact KV."""
    with torch.no_grad():
        st = model.start(batch["prompt_ids"], batch["prompt_mask"])
    st.s = st.s.detach().requires_grad_()
    model.continue_slots(st, K, rule, record=True)
    nll = answer_nll(model, st, batch)
    states, reads, _ = zip(*st.trace)
    grads = torch.autograd.grad(nll.sum(), [*states, *reads])  # rows are independent
    norms = torch.stack([g.float().norm(dim=-1) for g in grads], dim=1)  # (B, 2K)
    return nll.detach(), norms[:, :K], norms[:, K:]


def local_vjps(model, batch, rule, K, generator):
    """Vector-Jacobian products of s_t -> s_{t+1} with fixed incoming history, one shared upstream v.

    A_R^T v - A_S^T v should equal v, and A_R^T v - A_C^T v should equal v - P^T v.
    """
    with torch.no_grad():
        st = model.start(batch["prompt_ids"], batch["prompt_mask"])
    rows = []
    for t in range(1, K):
        v = torch.randn(st.s.shape, generator=generator).to(st.s)
        v = v / v.norm(dim=-1, keepdim=True)
        probe = st.fork()
        probe.s = s = st.s.detach().requires_grad_()
        model.consume(probe, rule)

        def pull(output, upstream):
            return torch.autograd.grad(output, s, upstream, retain_graph=True)[0]

        skip, stopped, plain = (
            pull(next_state(name, s, probe.x, probe.z, t), v) for name in ("s", "s_stopgrad", "x")
        )
        through_norm = pull(probe.x, v)  # P^T v
        columns = {
            "skip_minus_stopped_error": (skip - stopped - v).norm(dim=-1),
            "skip_minus_plain_error": (skip - plain - (v - through_norm)).norm(dim=-1),
            "norm_skip": skip.norm(dim=-1),
            "norm_stopped": stopped.norm(dim=-1),
            "norm_plain": plain.norm(dim=-1),
            "norm_through_final_norm": through_norm.norm(dim=-1),
        }
        rows += [{"t": t} | {k: c[i].item() for k, c in columns.items()} for i in range(len(v))]
        with torch.no_grad():
            model.consume(st, rule)
            model.advance(st, rule)
    return rows


@torch.no_grad()
def length_schedule(model, batches, cfg, rule, K):
    ratios = []
    for batch in batches:
        with autocast(cfg):
            st = model.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule, record=True)
        ratios.append(torch.stack([length_ratio(s, x)[:, 0] for s, x, _ in st.trace[: K - 1]], dim=1))
    return torch.cat(ratios).median(0).values.tolist()


@torch.no_grad()
def slot_use(model, tok, items, cfg, rule, stage):
    """Loss per question of the text this stage supervises, after four kinds of slot inputs.

    `swap` uses the inputs of another question, `noise` random directions of the same length.
    """
    marker_ids, K = model.backbone.marker_ids.tolist(), stage["latents"]
    order, donor = length_sorted(items), derangement(items)
    groups = [order[i : i + cfg["eval_batch"]] for i in range(0, len(order), cfg["eval_batch"])]
    batches = [collate([items[i] for i in g], stage["remove"], marker_ids, tok.pad_token_id, DEVICE) for g in groups]
    generator, own, rows = torch.Generator().manual_seed(SUBSET_SEED), [None] * len(items), [{} for _ in items]
    for group, batch in zip(groups, batches):
        with autocast(cfg):
            st = model.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule, record=True)
        for row, i in enumerate(group):
            own[i] = torch.stack([x[row] for _, x, _ in st.trace])
    for group, batch in zip(groups, batches):
        intact = torch.stack([own[i] for i in group])  # (B, K, d)
        noise = torch.randn(intact.shape, generator=generator).to(intact)
        noise *= intact.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
        inputs = {"own": intact, "swap": torch.stack([own[donor[i]] for i in group]), "noise": noise, "none": None}
        for name, x in inputs.items():
            with autocast(cfg):
                slots, given = (0, None) if x is None else (K, x.unbind(1))
                st = model.rollout(batch["prompt_ids"], batch["prompt_mask"], slots, rule, given)
                loss = answer_nll(model, st, batch, "loss_mask").tolist()
            for i, value in zip(group, loss):
                rows[i][name] = value
    return rows


def probe_records(cfg):
    """The fixed validation subsets: a prefix of one shuffled order, for states and for gradients."""
    records = load_records(cfg["dataset"], "val")
    random.Random(SUBSET_SEED).shuffle(records)
    return records[: cfg["probe_size"]], records[: cfg["gradient_size"]]


def missing_probes(cfg, arm, seed, probes):
    """Files of these probes that are absent or incomplete."""
    folder, missing = run_dir(cfg, arm, seed) / "diagnostics", []
    states, gradients = ([r["id"] for r in part] for part in probe_records(cfg))
    for name, ids in (("trace", states), ("transition", states), ("gradient", gradients)):
        if name in probes and not covers(folder / f"{name}.jsonl", ids):
            missing.append(f"{name}.jsonl")
    if "slots" in probes and not covers(folder / "slots.jsonl", [r["id"] for r in load_records(cfg["dataset"], "val")]):
        missing.append("slots.jsonl")
    if "gradient" in probes and not (folder / "vjp.jsonl").exists():
        missing.append("vjp.jsonl")
    if "schedule" in probes and not (folder.parent / "schedule.json").exists():
        missing.append("schedule.json")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", required=True, choices=list(RULES))
    parser.add_argument("--seed", type=int, required=True)
    probes = ["trace", "transition", "gradient", "schedule", "slots"]
    parser.add_argument("--probe", nargs="+", required=True, choices=probes)
    args = parser.parse_args()
    cfg, arm, seed = load_config(args.config), args.arm, args.seed
    if is_pruned(run_dir(cfg, arm, seed)):
        missing = missing_probes(cfg, arm, seed, args.probe)
        sys.exit(f"weights were deleted, cannot create {missing}" if missing else 0)
    model, tok = load_trained(cfg, arm, seed)
    rule, K = rule_for(cfg, arm, seed), trained_budget(cfg, arm)
    marker_ids = model.backbone.marker_ids.tolist()
    folder, tags = run_dir(cfg, arm, seed) / "diagnostics", {"arm": arm, "seed": seed}

    def batched(records, size):
        items = encode(records, tok)
        for i in range(0, len(records), size):
            yield records[i : i + size], collate(items[i : i + size], "all", marker_ids, tok.pad_token_id, DEVICE)

    probe_set, gradient_set = probe_records(cfg)

    if "trace" in args.probe:
        rows = []
        for chunk, batch in batched(probe_set, 64):
            with autocast(cfg):
                per_example = trace(model, batch, cfg, rule)
            rows += [{"id": r["id"], **row} for r, slots in zip(chunk, per_example) for row in slots]
        write_rows(folder / "trace.jsonl", rows, **tags)
        gain = model.backbone.final_norm.weight.float()
        stats = {"rms": gain.pow(2).mean().sqrt(), "cv": gain.std() / gain.mean(), "min": gain.min(), "max": gain.max()}
        (folder / "final_gain.json").write_text(json.dumps({k: v.item() for k, v in stats.items()}, indent=2))

    if "transition" in args.probe:
        rows = []
        for chunk, batch in batched(probe_set, 64):
            with autocast(cfg):
                rows += [row for example in transition(model, tok, chunk, batch, cfg, rule, K) for row in example]
        write_rows(folder / "transition.jsonl", rows, **tags)

    if "gradient" in args.probe:  # always the R update and its skip-stopped twin, at this arm's weights
        rows, vjps, generator = [], [], torch.Generator().manual_seed(SUBSET_SEED)
        for chunk, batch in batched(gradient_set, 16):
            for name in ("residual", "residual_stopgrad"):
                with autocast(cfg):
                    nll, at_state, at_read = answer_gradients(model, batch, RULES[name], K)
                for i, r in enumerate(chunk):
                    row = {"id": r["id"], "rule": name, "nll": nll[i].item()}
                    rows.append(row | {"grad_s": at_state[i].tolist(), "grad_x": at_read[i].tolist()})
        for _, batch in batched(gradient_set[:16], 8):
            with autocast(cfg):
                vjps += local_vjps(model, batch, RULES["residual"], K, generator)
        write_rows(folder / "gradient.jsonl", rows, **tags)
        write_rows(folder / "vjp.jsonl", vjps, **tags)

    if "slots" in args.probe:
        records = load_records(cfg["dataset"], "val")
        rows = slot_use(model, tok, encode(records, tok), cfg, rule, arm_stages(cfg, arm)[-1])
        write_rows(folder / "slots.jsonl", [{"id": r["id"], **row} for r, row in zip(records, rows)], **tags)

    if "schedule" in args.probe:
        train = load_records(cfg["dataset"], "train", cfg["schedule_size"])
        medians = length_schedule(model, (b for _, b in batched(train, 64)), cfg, rule, K)
        payload = {"median_a": medians, "examples": len(train), "split": "train"}
        (run_dir(cfg, arm, seed) / "schedule.json").write_text(json.dumps(payload, indent=2))
        print("schedule", medians)


if __name__ == "__main__":
    main()
