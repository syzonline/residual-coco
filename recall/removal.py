"""Does an update remove the value that it replaces? A test on the finished one-vector models of the task with several changes.

    python -m recall.removal --config configs/recall_series.yaml --arm residual --seed 17 --split val

The next state is alpha_t s_t plus an update. Here the update of the last transition comes from a twin document that differs in one token: the value
that the asked fact had right before its last change. An update that removes this value now removes the wrong one, and the real one comes back.
If the update only adds the new value, the answers stay the same. The last event is the only one, or it follows four other changes of the same fact.
Saves the answers in runs/.../eval/removal_<split>.npz. recall.analyze shows them in the report of recall_series_again.
"""

import argparse
from dataclasses import replace

import numpy as np
import torch

from checkpoints import DEVICE, autocast
from recall.data import TRANSITIONS, collate, load_pools, load_rows, series_episode, unused_values
from recall.model import CARRY_ARMS
from recall.runs import folder, load, load_trained
from rollout import step_alpha

WORLDS = ("one change", "five changes")


def twins(pools, row, other):
    """{world: (episode, its twin, previous value)}. Only the changed fact is asked for, and `other` is its previous value in the twin."""
    place, values, new = row["changed"][-1], list(row["values"]), list(row["new"])
    values[place] = new[-2] = other
    make = lambda r: series_episode(pools, r, TRANSITIONS, again=True, asked=[place])
    alone = lambda e: replace(e, events={TRANSITIONS: e.events[TRANSITIONS]})
    return {"one change": (alone(make(row)), alone(make(row | {"values": values})), row["values"][place]),
            "five changes": (make(row), make(row | {"new": new}), row["new"][-2])}


def next_state(model, rule, s, source, t, event):
    """s_{t+1} for the state s, with the update that the network computes from the state `source`."""
    carry = step_alpha(rule.carry, t, rule.gamma)
    return carry * s.float() + model.strict_step(source, t, rule, event)[0].float() - carry * source.float()


@torch.no_grad()
def answers(model, tok, method, cfg, split):
    """(documents, worlds, own update or that of the twin) tokens, and the last value, the previous one and the one of the twin."""
    pools, rows, markers, rng = load_pools(), load_rows("series", split), model.backbone.marker_ids.tolist(), np.random.default_rng(5)
    others = [unused_values(rng, pools, r["values"] + r["new"], 1)[0] for r in rows]
    made, pred = [twins(pools, r, o) for r, o in zip(rows, others)], np.full((len(rows), len(WORLDS), 2), -1, np.int32)
    for load_ in sorted({r["load"] for r in rows}):
        same = [i for i, r in enumerate(rows) if r["load"] == load_]
        for part in (same[at : at + cfg["eval_batch"]] for at in range(0, len(same), cfg["eval_batch"])):
            for w, world in enumerate(WORLDS):
                own, twin = (collate([made[i][world][k] for i in part], markers, tok.pad_token_id, DEVICE, answers=False) for k in (0, 1))
                with autocast(cfg):
                    first = [model.core.start(b["write"]["document"], b["write"]["document_mask"]).s for b in (own, twin)]
                    s, source = (model.strict_states(x, method, b["write"]["events"], TRANSITIONS)[-1] for x, b in zip(first, (own, twin)))
                    for u, updating in enumerate((s, source)):
                        memory = model.vector_memory(next_state(model, method.rule, s, updating, TRANSITIONS, own["write"]["events"][TRANSITIONS]))
                        pred[part, w, u] = model.next_logits(memory, own["suffix"], own["suffix_mask"]).argmax(-1).cpu().numpy()
    previous = np.array([[m[w][2] for w in WORLDS] for m in made])
    return {"pred": pred, "last": np.array([r["new"][-1] for r in rows]), "previous": previous, "twin": np.array(others)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", required=True, choices=CARRY_ARMS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    args = parser.parse_args()
    cfg = load(args.config)
    out = folder(cfg, "state", args.arm, args.seed) / "eval" / f"removal_{args.split}.npz"
    if out.exists():
        print(f"{out} exists")
        return
    model, tok, method = load_trained(cfg, "state", args.arm, args.seed)
    found = answers(model, tok, method, cfg, args.split)
    np.savez_compressed(out, **found)
    for w, world in enumerate(WORLDS):
        rates = {name: [round(100 * float((found["pred"][:, w, u] == gold).mean()), 1) for u in (0, 1)] for name, gold in
                 (("last", found["last"]), ("previous", found["previous"][:, w]), ("twin's previous", found["twin"]))}
        print(f"{cfg['name']} {args.arm} seed {args.seed} {args.split}, {world}: percent with the own update and with that of the twin: {rates}")


if __name__ == "__main__":
    main()
