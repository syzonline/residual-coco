"""What a slot passes on and what it adds, in the finished one-vector models of delayed recall.

    python -m recall.parts --split val --seeds 17 29 43

The next state is a sum of two parts, s_{t+1} = b_t + D_t. The update D_t = z_t - x_t - p_t is what the network computes. The rest is passed on: x_t + p_t
in C, s_t in R, a mixture in StepDecay. For a second and a third score one part is replaced in every transition by its mean over the documents of the
batch, which says nothing about a single one. The facts that survive this are in the other part. Target question only.
Writes parts.csv (recall) and part_sizes.csv into the report folder. Needs the weights.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from analyze import table, write_csv
from checkpoints import DEVICE, autocast
from recall.analyze import SHORT
from recall.data import collate, load_pools, load_rows, static_episode
from recall.runs import folder, load, load_trained, report_dir
from rollout import effective_carry

ARMS = ("coconut", "residual", "residual_step_decay")
AVERAGED = ("nothing", "the update", "the part that is passed on")
SIZES = ("size of the part that is passed on", "size of the update", "document part of the first", "document part of the second", "cosine of the document parts")


def split_step(model, rule, s, t):
    """(b_t, D_t) of the transition from slot t, with s_{t+1} = b_t + D_t."""
    new, (_, x, _) = model.strict_step(s, t, rule)
    added = model.backbone.added(torch.zeros(len(s), dtype=torch.long, device=s.device))
    passed = effective_carry(rule.carry, s.float(), x.float(), t, added=added, gamma=rule.gamma)
    return passed, new.float() - passed


def sizes(passed, update):
    """Five numbers per document. Sizes are root mean squares, the document part is the difference from the mean over the batch."""
    rms, part = lambda v: v.pow(2).mean(-1).sqrt(), lambda v: v - v.mean(0)
    return torch.stack([rms(passed), rms(update), rms(part(passed)), rms(part(update)), F.cosine_similarity(part(passed), part(update), dim=-1)], 1)


@torch.no_grad()
def measure(cfg, arm, seed, split):
    """Hits by (averaged part, load, budget) and SIZES by (load, transition), as means over the documents."""
    model, tok, method = load_trained(cfg, "state", arm, seed)
    pools, rows, markers, last = load_pools(), load_rows("static", split), model.backbone.marker_ids.tolist(), max(cfg["budgets"])
    hits, found = {}, {}
    for n in cfg["primary_loads"]:
        episodes = [static_episode(pools, r) for r in rows if r["load"] == n]
        for at in range(0, len(episodes), cfg["eval_batch"]):
            batch = collate(episodes[at : at + cfg["eval_batch"]], markers, tok.pad_token_id, DEVICE, answers=False)
            gold = torch.tensor([e.queries[0].answer[0] for e in episodes[at : at + cfg["eval_batch"]]], device=DEVICE)
            with autocast(cfg):
                first = model.core.start(batch["write"]["document"], batch["write"]["document_mask"]).s
                for averaged in AVERAGED:
                    s = first
                    for t in range(1, last + 1):
                        if t in cfg["budgets"]:
                            answers = model.next_logits(model.vector_memory(s), batch["suffix"], batch["suffix_mask"]).argmax(-1)
                            hits.setdefault((averaged, n, t), []).extend((answers == gold).tolist())
                        if t < last:
                            passed, update = split_step(model, method.rule, s, t)
                            if averaged == "nothing":
                                found.setdefault((n, t), []).extend(sizes(passed, update).tolist())
                            elif averaged == "the update":
                                update = update.mean(0, keepdim=True)
                            else:
                                passed = passed.mean(0, keepdim=True)
                            s = passed + update
    return {k: 100 * float(np.mean(v)) for k, v in hits.items()}, {k: np.mean(v, 0) for k, v in found.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/recall_static.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    args = parser.parse_args()
    cfg, recall, numbers = load(args.config), [], []
    for arm in ARMS:
        seeds = [s for s in args.seeds if (folder(cfg, "state", arm, s) / "selection.json").exists()]
        runs = [measure(cfg, arm, s, args.split) for s in seeds]
        if not runs:
            continue
        over_loads = lambda hits, averaged, K: float(np.mean([hits[averaged, n, K] for n in cfg["primary_loads"]]))
        for averaged in AVERAGED:
            by_seed = {K: [over_loads(hits, averaged, K) for hits, _ in runs] for K in cfg["budgets"]}
            top = f"per seed at K={max(cfg['budgets'])}"
            recall.append({"arm": SHORT[arm], "seeds": len(seeds), "averaged over documents": averaged} | {f"K={K}": round(float(np.mean(v)), 4) for K, v in by_seed.items()}
                          | {top: " / ".join(f"{v:.1f}" for v in by_seed[max(cfg["budgets"])])})
        for t in range(1, max(cfg["budgets"])):
            mean = np.mean([found[n, t] for _, found in runs for n in cfg["primary_loads"]], 0)
            numbers.append({"arm": SHORT[arm], "seeds": len(seeds), "after slot": t} | {k: round(float(v), 4) for k, v in zip(SIZES, mean)})
    out = report_dir(cfg, args.split)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("parts", recall), ("part_sizes", numbers)):
        write_csv(out / f"{name}.csv", rows)
        print(table(rows, list(rows[0])) if rows else f"{name}: no finished runs")


if __name__ == "__main__":
    main()
