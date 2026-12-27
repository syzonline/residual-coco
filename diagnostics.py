"""Mechanism measurements on fixed subsets. Hooks and extra passes stay out of the timed runs.

    python diagnostics.py --config configs/gsm_main.yaml --arm residual --seed 17 --probe trace transition gradient

Probes
    trace       per-slot scale, direction and motion, paired with answer NLL after stopping at each budget
    fork        set the coefficient of one transition to 0 or 1, then let the model recompute every later slot
    routes      hide older slots from later slots, from the answer or from both, with and without the carry
    readout     rank of every written step's result among the next-token predictions at each slot
    transition  replace the carry once, at transition 3 of 6, from one shared state and history
    gradient    answer-NLL gradients at every slot with and without the explicit skip, and local VJPs
    schedule    median length ratio per step on training examples, for the fixed_magnitude arm
    slots       loss of the last stage's own text with intact, swapped, random and no slot inputs, all of val

With --missing, probes whose files are already complete are skipped.
"""

import argparse
import json
import random
import re
import sys

import torch

from checkpoints import DEVICE, autocast, load_trained, rule_for
from config import arm_stages, covers, is_pruned, load_config, run_dir, trained_budget, write_rows
from data import SUBSET_SEED, collate, encode, load_records
from evaluate import answer_nll, decode_rows, derangement, length_sorted, replaced_inputs
from rollout import RULES, effective_carry, hide, length_ratio, next_state, step_alpha

BRANCHES = ("coconut", "magnitude", "direction", "residual")
FORKS = (1, 3, 5)  # transitions replaced by the fork probe
ROUTES = {"intact": (True, True), "slots": (False, True), "answer": (True, False), "both": (False, False)}  # who may see older slots


def degrees(u, v):
    """Angle per row. Stable for small angles, unlike arccos of the cosine."""
    u, v = u / u.norm(dim=-1, keepdim=True), v / v.norm(dim=-1, keepdim=True)
    return torch.rad2deg(2 * torch.atan2((u - v).norm(dim=-1), (u + v).norm(dim=-1)))


def relative_update(delta, carry):
    """|D| / |b|, the same for the part of D orthogonal to b, and the cosine of D and b."""
    length = carry.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    along = (delta * carry / length).sum(-1, keepdim=True)
    r, q = delta.norm(dim=-1) / length[:, 0], (delta - along * carry / length).norm(dim=-1) / length[:, 0]
    return r, q, along[:, 0] / delta.norm(dim=-1).clamp_min(1e-12)


def slot_metrics(rule, epsilon, t, s, x, z, added, x_next, s_next):
    """Per-row measurements of slot t and its net update. x_next and s_next are None after the last slot.

    The columns ending in `_b` describe the transition t -> t + 1 against its effective carry b_t, so that
    s_{t+1} = b_t + D_t. `q` is the older convention, whose carry for C is x_t without the position embedding.
    """
    delta = z - x - added
    carry = effective_carry(rule.carry, s, x, t, rule.schedule, added, rule.gamma)
    out = {
        "rms_s": s.pow(2).mean(-1).sqrt(),
        "a": length_ratio(s, x)[:, 0],
        "cos_s_x": torch.cosine_similarity(s, x, dim=-1),
        "delta_norm": delta.norm(dim=-1),
        "q": relative_update(delta, x if rule.carry == "x" else carry)[1],
        "epsilon_share": epsilon / s.pow(2).mean(-1),  # departure of N from exact scale invariance
    }
    if x_next is not None:
        out["read_turn_deg"] = degrees(x, x_next)  # what the model reads
        out["state_turn_deg"] = degrees(s, s_next)  # the raw state, without the gain
        out["r_b"], out["q_b"], out["cos_b"] = relative_update(delta, carry)
        out["rms_b"], out["rms_delta"] = (v.pow(2).mean(-1).sqrt() for v in (carry, delta))
        alpha = step_alpha(rule.carry, t, rule.gamma)
        if alpha is not None:
            out["alpha"] = torch.full_like(out["rms_s"], alpha)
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
        added = model.backbone.added(first + t - 1)
        columns = {k: v.tolist() for k, v in slot_metrics(rule, epsilon, t, s, x, z, added, x_next, s_next).items()}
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
        scored = decode_rows(model, tok, st, records, cfg["max_new_tokens"]["answer"])
        for i, row in enumerate(scored):
            extra = {"branch": name, "at": at, "nll": nll[i], "next_read_turn_deg": turn[i]}
            out[i].append(row | extra | {"next_read_change": change[i]})
    return out


@torch.no_grad()
def live_forks(model, tok, records, batch, cfg, rule, K):
    """Set alpha_t to 0 or 1 at one transition t, or leave it native, then finish the K slots with the native rule.

    All branches of a transition share prompt, weights and the KV of slots 1..t, and compute every later slot anew.
    The native branch must repeat the uninterrupted rollout, whose NLL and text are stored for comparison.
    """
    limit, out = cfg["max_new_tokens"]["answer"], [[] for _ in records]
    whole = model.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule)
    whole_nll = answer_nll(model, whole.fork(), batch).tolist()
    whole_text = [r["text"] for r in decode_rows(model, tok, whole, records, limit)]
    trunk = model.start(batch["prompt_ids"], batch["prompt_mask"])
    for at in (t for t in FORKS if t < K):
        if trunk.x is not None:
            model.advance(trunk, rule)
        model.continue_slots(trunk, at, rule)
        reads = {}
        for branch, first in (("native", rule), ("0", RULES["coconut"]), ("1", RULES["residual"])):
            st = trunk.fork()
            model.advance(st, first)
            reads[branch] = model.read(st, rule)
            model.continue_slots(st, K, rule)
            nll, turn = answer_nll(model, st.fork(), batch).tolist(), degrees(reads["native"], reads[branch]).tolist()
            for i, row in enumerate(decode_rows(model, tok, st, records, limit)):
                row |= {"at": at, "branch": branch, "alpha": step_alpha(first.carry, at, first.gamma), "K": K, "nll": nll[i]}
                row |= {"next_read_turn_deg": turn[i], "whole_nll": whole_nll[i], "whole_text": whole_text[i]}
                out[i].append(row)
    return out


@torch.no_grad()
def cut_routes(model, tok, records, batch, cfg, rule, K):
    """What brings earlier results forward: attention to older slots, or the carry? Fixed weights, one or both removed.

    `slots` hides older slots from later ones, `answer` hides all but the last slot from the answer. Every slot reads its own
    recomputed state, and the question stays visible.
    """
    if model.newest_only:
        raise ValueError("this model never sees older slots, so there is no route to cut")
    trunk, P, out = model.start(batch["prompt_ids"], batch["prompt_mask"]), batch["prompt_mask"].shape[1], [[] for _ in records]
    for carry, used in {"own": rule, "none": RULES["coconut"]}.items():
        for route, (slots_see, answer_sees) in ROUTES.items():
            st = trunk.fork()
            while True:
                visible = st.mask
                st.mask = visible if slots_see else hide(visible, P)
                model.consume(st, used)
                st.mask = torch.cat([visible, st.mask[:, -1:]], dim=1)
                if st.t == K:
                    break
                model.advance(st, used)
            st.mask = st.mask if answer_sees else hide(st.mask, P, P + K - 1)
            nll = answer_nll(model, st.fork(), batch).tolist()
            for i, row in enumerate(decode_rows(model, tok, st, records, cfg["max_new_tokens"]["answer"])):
                out[i].append(row | {"carry": carry, "route": route, "K": K, "nll": nll[i]})
    return out


@torch.no_grad()
def step_readout(model, tok, records, donors, batch, rule, K):
    """Rank of the first token of each step's result at the output of every slot, 0 being the most likely token.

    `other` is the same for the result that another question has at this step, which shows how often a number fits by chance.
    """
    trace = model.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule, record=True).trace
    logits = model.backbone.lm_head(model.backbone.norm(torch.stack([z for _, _, z in trace], dim=1)))  # (B, K, V)

    def ranks(scores, step):
        value = re.search(r"=\s*([^<>=]+?)\s*>*$", step)
        if value is None:
            return None
        first = [tok(text, add_special_tokens=False)["input_ids"][0] for text in (value[1], " " + value[1])]
        return (scores > scores[:, first].amax(-1, keepdim=True)).sum(-1).tolist()

    out = [[] for _ in records]
    for row, record, donor, scores in zip(out, records, donors, logits):
        for number, step in enumerate(record["steps"], start=1):
            other = ranks(scores, donor["steps"][number - 1]) if number <= len(donor["steps"]) else None
            row.append({"id": record["id"], "source_id": record["source_id"], "step": number, "rank": ranks(scores, step), "other": other})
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
def slot_use(model, tok, items, cfg, rule, stage, controls=("swap", "noise", "none")):
    """Loss per question of the text this stage supervises, after the run's own slots and after each control.

    `noise` gives every slot a random direction of the same length and `none` drops the slots. The other controls are
    those of evaluate.replaced_inputs, for example `swap` with the inputs of another question.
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
        other = torch.stack([own[donor[i]] for i in group])
        noise = torch.randn(intact.shape, generator=generator).to(intact)
        noise *= intact.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
        fixed = {"own": intact, "noise": noise, "none": None}
        for name in ("own", *controls):
            x = fixed[name] if name in fixed else replaced_inputs(name, intact, other)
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
    with_steps = [r["id"] for r in probe_records(cfg)[0] if r["steps"]]
    for name, ids in (("trace", states), ("fork", states), ("routes", states), ("readout", with_steps), ("transition", states),
                      ("gradient", gradients)):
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
    probes = ["trace", "fork", "routes", "readout", "transition", "gradient", "schedule", "slots"]
    parser.add_argument("--probe", nargs="+", required=True, choices=probes)
    parser.add_argument("--missing", action="store_true", help="skip probes that are already complete")
    args = parser.parse_args()
    cfg, arm, seed = load_config(args.config), args.arm, args.seed
    if is_pruned(run_dir(cfg, arm, seed)):
        missing = missing_probes(cfg, arm, seed, args.probe)
        sys.exit(f"weights were deleted, cannot create {missing}" if missing else 0)
    if args.missing:
        args.probe = [p for p in args.probe if missing_probes(cfg, arm, seed, [p])]
        if not args.probe:
            print("already complete")
            return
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

    if "fork" in args.probe:
        rows = []
        for chunk, batch in batched(probe_set, 64):
            with autocast(cfg):
                rows += [row for example in live_forks(model, tok, chunk, batch, cfg, rule, K) for row in example]
        write_rows(folder / "fork.jsonl", rows, **tags)

    if "routes" in args.probe:
        rows = []
        for chunk, batch in batched(probe_set, 64):
            with autocast(cfg):
                rows += [row for example in cut_routes(model, tok, chunk, batch, cfg, rule, K) for row in example]
        write_rows(folder / "routes.jsonl", rows, **tags)

    if "readout" in args.probe:
        rows, donor = [], dict(zip((r["id"] for r in probe_set), (probe_set[i] for i in derangement(encode(probe_set, tok)))))
        for chunk, batch in batched(probe_set, 64):
            with autocast(cfg):
                found = step_readout(model, tok, chunk, [donor[r["id"]] for r in chunk], batch, rule, K)
            rows += [row for example in found for row in example]
        write_rows(folder / "readout.jsonl", rows, **tags)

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
