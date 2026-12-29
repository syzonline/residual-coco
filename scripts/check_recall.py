"""Recompute the answers of the one-vector models with a second implementation, and compare them with the saved ones.

    python scripts/check_recall.py --study static --split test --seed 17

Written from the brief with plain Hugging Face GPT-2. It shares the data files, the weights and nothing else with recall/, and it runs in FP32.
A document is `head neutral newline`, then `key : value newline` per record. The reader gets <eot> key :. Positions start at 0 in every pass.
For short_squad it answers 500 questions one by one at six slots, without padding or a cache. The reader gets <eot> question newline Answer:.
"""

import argparse
import json
import os
import re
import string
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("RC_WORKSPACE", ROOT / "workspace"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BOT, EOT = 50257, 50258
CARRY = {"coconut": lambda t: 0.0, "residual": lambda t: 1.0, "residual_first": lambda t: float(t == 1), "residual_step_decay": lambda t: 0.5 ** (t - 1), "identity": None}


def load_model(path):
    state = {"transformer." + k.split("transformer.", 1)[1]: v for k, v in torch.load(path, weights_only=True, map_location="cpu").items() if "transformer." in k}
    hf = GPT2LMHeadModel.from_pretrained(WORKSPACE / "models" / "gpt2")
    hf.resize_token_embeddings(len(state["transformer.wte.weight"]))
    missing, unexpected = hf.load_state_dict(state, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.tie_weights()
    return hf.eval().to(DEVICE)


class OneVector:
    def __init__(self, hf, colon):
        self.hf, self.colon, self.emb, self.norm, self.p = hf, colon, hf.transformer.wte, hf.transformer.ln_f, hf.transformer.wpe.weight

    def last(self, inputs):
        """Output of the last block at the last position, before the final norm. Every call is a fresh pass."""
        kept, positions = [], torch.arange(inputs.shape[1], device=DEVICE).expand(len(inputs), -1)
        hook = self.norm.register_forward_pre_hook(lambda module, args: kept.append(args[0]))
        self.hf.transformer(inputs_embeds=inputs, position_ids=positions, use_cache=False)
        hook.remove()
        return kept[0][:, -1]

    def write(self, documents, K, alpha, events):
        s = self.last(self.emb(documents))
        for t in range(1, K if alpha else 1):
            x = self.norm(s)
            inputs = torch.cat([self.emb(events[t]), x[:, None]], 1) if t in events else x[:, None]
            s = self.last(inputs) + alpha(t) * (s - x - self.p[inputs.shape[1] - 1])
        return self.norm(s)

    def read(self, memory, keys):
        query = torch.stack([torch.full_like(keys, EOT), keys, torch.full_like(keys, self.colon)], 1)
        return self.hf.lm_head(self.norm(self.last(torch.cat([memory[:, None], self.emb(query)], 1)))).argmax(-1).cpu().numpy()


@torch.no_grad()
def compare(study, arm, seed, split):
    """Share of identical answers, and the recomputed score by K: recall, or the untouched and the changed fact both right. The change comes
    before slot 3. In the series all five transitions bring one, to five facts or all to the last one, and the answers about all six facts are compared."""
    folder, records, task = WORKSPACE / "runs" / "recall" / study / "state" / arm / f"seed{seed}", WORKSPACE / "records" / "recall", study.removesuffix("_again")
    fixed, rows = json.loads((records / "pools.json").read_text())["fixed"], [json.loads(line) for line in (records / task / f"{split}.jsonl").open()]
    record = lambda k, v: [k, fixed["map"], v, fixed["end"]]
    tokens = lambda lists: torch.tensor(lists, device=DEVICE)
    model, saved, same, right = OneVector(load_model(folder / "best.pt"), fixed["map"]), np.load(folder / "eval" / f"{split}.npz"), [], {}
    for load in {"static": (2, 4, 8, 16), "edits": (4, 8, 16), "series": (6, 8, 16)}[task]:
        for at in np.array_split(np.array([i for i, r in enumerate(rows) if r["load"] == load]), 4):
            part = [rows[i] for i in at]
            documents = tokens([[fixed["head"], fixed["neutral"], fixed["end"], *(x for kv in zip(r["keys"], r["values"]) for x in record(*kv)), BOT] for r in part])
            asked = lambda which: tokens([r["keys"][i] for r, i in zip(part, which)])
            if task == "static":
                target = [r["queries"][0] for r in part]
                gold = np.array([r["values"][i] for r, i in zip(part, target)])
                for b, K in enumerate(saved["uncued.budgets"].tolist()):
                    got = model.read(model.write(documents, K, CARRY[arm], {}), asked(target))
                    same.append(got == saved["uncued.pred"][at, 0, b])
                    right.setdefault(K, {}).setdefault(load, []).append(got == gold)
            elif task == "series":
                for world, label in (("several", 6), ("again", "6, one fact")):
                    hit = lambda r, t: r["changed"][t - 1 if world == "several" else 4]
                    events = {t: tokens([[fixed["update"], *record(r["keys"][hit(r, t)], r["new"][t - 1])] for r in part]) for t in range(1, 6)}
                    memory = model.write(documents, 6, CARRY[arm], events)
                    got = np.stack([model.read(memory, asked([[r["a"], *r["changed"]][fact] for r in part])) for fact in range(6)], 1)
                    same.append((got == saved[f"{world}.pred"][at, -1]).ravel())
                    second, gold = [r["turns"][0] if world == "several" else 5 for r in part], np.array([r["new"] for r in part])
                    good = got[np.arange(len(part)), second] == gold[np.arange(len(part)), np.array(second) - 1]
                    right.setdefault(label, {}).setdefault(load, []).append(good & (got[:, 0] == [r["values"][r["a"]] for r in part]))
            else:
                memory = model.write(documents, 6, CARRY[arm], {3: tokens([[fixed["update"], *record(r["keys"][r["b"]], r["new"])] for r in part])})
                a, b = (model.read(memory, asked([r[q] for r in part])) for q in ("a", "b"))
                same.append((np.stack([a, b], 1) == saved["worlds.pred"][at, 0, 1]).all(1))
                good = [x == r["values"][r["a"]] and y == r["new"] for x, y, r in zip(a, b, part)]
                right.setdefault(6, {}).setdefault(load, []).append(np.array(good))
    return 100 * np.concatenate(same).mean(), {K: round(float(100 * np.mean([np.concatenate(v).mean() for v in loads.values()])), 2) for K, loads in right.items()}


def official(text):
    """The normalization of the SQuAD 1.1 evaluation script."""
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in text.lower() if c not in set(string.punctuation))).split())


@torch.no_grad()
def compare_text(study, arm, seed, split, questions=500):
    """Share of questions with the same answer text, and exact match on them: recomputed, and as saved."""
    folder, tok = WORKSPACE / "runs" / "recall" / study / "state" / arm / f"seed{seed}", GPT2TokenizerFast.from_pretrained(WORKSPACE / "models" / "gpt2")
    rows = [json.loads(line) for line in (WORKSPACE / "records" / "recall" / study / f"{split}.jsonl").open()]
    saved = [json.loads(line) for line in (folder / "eval" / f"{split}.jsonl").open()]
    model, chosen, same, em, old = OneVector(load_model(folder / "best.pt"), None), np.linspace(0, len(rows) - 1, questions).astype(int), [], [], []
    ids = lambda *lists: torch.tensor([sum(lists, [])], device=DEVICE)
    for r, before in ((rows[i], saved[i]) for i in chosen):
        assert r["id"] == before["id"]
        memory, answer = model.write(ids(tok(r["document"])["input_ids"], [BOT]), 6, CARRY[arm], {}), []
        while len(answer) < 32 and tok.eos_token_id not in answer:
            reader = torch.cat([memory[:, None], model.emb(ids([EOT], tok(r["question"] + "\nAnswer:")["input_ids"], answer))], 1)
            answer.append(int(model.hf.lm_head(model.norm(model.last(reader))).argmax()))
        text = tok.decode([t for t in answer if t != tok.eos_token_id]).strip()
        at = before["budgets"].index(6) if len(before["text"]) > 1 else 0
        same.append(text == before["text"][at])
        em.append(any(official(text) == official(a) for a in r["answers"]))
        old.append(before["em"][at])
    return 100 * np.mean(same), {"recomputed": round(float(100 * np.mean(em)), 1), "saved": round(float(100 * np.mean(old)), 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", choices=["static", "edits", "series", "series_again", "short_squad"], required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    check, kind, what = (compare_text, "jsonl", "exact match") if args.study == "short_squad" else (compare, "npz", "recomputed score by K")
    for arm in CARRY:
        if (WORKSPACE / "runs" / "recall" / args.study / "state" / arm / f"seed{args.seed}" / "eval" / f"{args.split}.{kind}").exists():
            share, score = check(args.study, arm, args.seed, args.split)
            print(f"{args.study} {arm:20s} seed {args.seed} {args.split}: {share:.1f}% same answers, {what} {score}", flush=True)
