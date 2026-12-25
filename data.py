"""Preparation, serialization, masking and scoring.

    python data.py gsm_aug --source <coconut repo>/data
    python data.py prosqa --source <coconut repo>/data
    python data.py gsm_original [--source <local copy of openai/gsm8k>]

Each command writes records/<dataset>/{train,val,test}.jsonl, train_order.json and summary.json.
A record is {id, source_id, split, question, steps, answer} plus path_length for ProsQA.
"""

import argparse
import json
import random
import re
from collections import Counter, deque
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from config import RECORDS

SUBSET_SEED = 2026
DELIMITER = "### "
EXPECTED = {  # counts stated by the Coconut paper and release
    "gsm_aug": {"train": 385620, "val": 500, "test": 1319},
    "prosqa": {"train": 17886, "val": 300, "test": 500},
}

# ----------------------------------------------------------------------------------------- preparation


def question_key(question):
    return " ".join(question.lower().split())


def shortest_path(row):
    """Edges from root to target in the ProsQA graph."""
    children = {}
    for a, b in row["edges"]:
        children.setdefault(a, []).append(b)
    depth, queue = {row["root"]: 0}, deque([row["root"]])
    while queue:
        node = queue.popleft()
        for child in children.get(node, []):
            if child not in depth:
                depth[child] = depth[node] + 1
                queue.append(child)
    return depth.get(row["target"])


def read_coconut_release(prefix, source):
    """gsm_*.json or prosqa_*.json from the official repository."""
    rows = {}
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        rows[split] = json.loads((Path(source) / f"{prefix}_{name}.json").read_text())
    return rows


def read_original_gsm8k(source):
    """openai/gsm8k main. Holds out 500 train questions and removes <<...>> calculator annotations."""
    from datasets import load_dataset

    raw = load_dataset(source or "openai/gsm8k", "main")

    def convert(row):
        solution, answer = row["answer"].split("####")
        lines = re.sub(r"<<.*?>>", "", solution).split("\n")
        return {"question": row["question"], "steps": lines, "answer": answer}

    train = [convert(r) for r in raw["train"]]
    random.Random(SUBSET_SEED).shuffle(train)
    return {"train": train[500:], "val": train[:500], "test": [convert(r) for r in raw["test"]]}


def prepare(dataset, source):
    rows = {
        "gsm_aug": lambda: read_coconut_release("gsm", source),
        "prosqa": lambda: read_coconut_release("prosqa", source),
        "gsm_original": lambda: read_original_gsm8k(source),
    }[dataset]()

    out = RECORDS / dataset
    out.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": dataset, "source": str(source or "openai/gsm8k (hub)"), "splits": {}}
    held_out = {s: {question_key(r["question"]) for r in rows[s]} for s in ("val", "test")}
    summary["val_test_question_overlap"] = len(held_out["val"] & held_out["test"])

    for split in ("train", "val", "test"):
        records, seen, dropped = [], {}, Counter()
        for i, row in enumerate(rows[split]):
            key, answer = question_key(row["question"]), row["answer"].strip()
            if split == "train" and not answer:
                dropped["empty_answer"] += 1
                continue
            if split == "train" and any(key in keys for keys in held_out.values()):
                dropped["question_in_val_or_test"] += 1
                continue
            record = {
                "id": f"{dataset}-{split}-{i:06d}",
                "source_id": seen.setdefault(key, f"{dataset}-{split}-{i:06d}"),  # groups repeated questions
                "split": split,
                "question": row["question"].strip(),
                "steps": [s.strip() for s in row["steps"] if s.strip()],
                "answer": answer.replace(",", "") if dataset != "prosqa" else answer,
            }
            if "edges" in row:
                record["path_length"] = shortest_path(row)
            records.append(record)
        with open(out / f"{split}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        summary["splits"][split] = {
            "raw_rows": len(rows[split]),
            "expected_rows": EXPECTED.get(dataset, {}).get(split),
            "kept": len(records),
            "dropped": dict(dropped),
            "distinct_questions": len(seen),
            "rows_without_steps": sum(not r["steps"] for r in records),
            "unparsed_gold": sum(parse_answer(DELIMITER + r["answer"], dataset) is None for r in records),
            "steps_per_row": dict(sorted(Counter(len(r["steps"]) for r in records).items())),
        }
        if split == "train":  # one fixed order: a subset of size n is always its first n ids
            order = [r["id"] for r in records]
            random.Random(SUBSET_SEED).shuffle(order)
            (out / "train_order.json").write_text(json.dumps(order))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def load_records(dataset, split, subset=None):
    """All records of a split, or the first `subset` rows of the fixed training order."""
    with open(RECORDS / dataset / f"{split}.jsonl") as f:
        records = [json.loads(line) for line in f]
    if split == "train":
        by_id = {r["id"]: r for r in records}
        order = json.loads((RECORDS / dataset / "train_order.json").read_text())
        records = [by_id[i] for i in order[:subset]]
    return records


# --------------------------------------------------------------------------------------- serialization


def encode(records, tok):
    """Tokenize the fixed pieces once: question + newline, each step + newline, delimiter + answer + EOS.

    `scored` marks tokens that contain answer text. Qwen splits "### 18" into "###", " ", "1", "8" but
    "### Sally" into "###", " Sally", so the boundary comes from character offsets.
    """
    questions = tok([r["question"] + "\n" for r in records], add_special_tokens=False)["input_ids"]
    answers = tok([DELIMITER + r["answer"] for r in records], add_special_tokens=False, return_offsets_mapping=True)
    flat = [s + "\n" for r in records for s in r["steps"]]
    steps = iter(tok(flat, add_special_tokens=False)["input_ids"] if flat else [])
    return [
        {
            "question": q,
            "steps": [next(steps) for _ in r["steps"]],
            "answer": a + [tok.eos_token_id],
            "scored": [int(end > len(DELIMITER)) for _, end in offsets] + [0],
        }
        for r, q, a, offsets in zip(records, questions, answers["input_ids"], answers["offset_mapping"])
    ]


def collate(items, remove, marker_ids, pad, device="cpu"):
    """Prompt = question <bot>, left-padded. Suffix = <eot> kept-steps answer EOS, right-padded.

    The K slots sit between the two and never appear as tokens. `remove` is the number of leading steps
    to drop, or "all". loss_mask covers kept steps, delimiter, answer and EOS. score_mask covers answer
    text only. Both are aligned with suffix_ids and are 0 on <eot> and padding.
    """
    bot, eot, _ = marker_ids
    prompts, suffixes, scores = [], [], []
    for item in items:
        kept = [] if remove == "all" else item["steps"][remove:]
        rationale = [token for step in kept for token in step]
        prompts.append(item["question"] + [bot])
        suffixes.append([eot] + rationale + item["answer"])
        scores.append([0] * (1 + len(rationale)) + item["scored"])
    P, S = max(map(len, prompts)), max(map(len, suffixes))

    def left(rows):
        return torch.tensor([[pad] * (P - len(r)) + r for r in rows], device=device)

    def right(rows, fill):
        return torch.tensor([r + [fill] * (S - len(r)) for r in rows], device=device)

    prompt_len = torch.tensor([len(p) for p in prompts], device=device)[:, None]
    suffix_len = torch.tensor([len(s) for s in suffixes], device=device)[:, None]
    column = torch.arange(S, device=device)[None]
    suffix_mask = (column < suffix_len).long()
    return {
        "prompt_ids": left(prompts),
        "prompt_mask": (torch.arange(P, device=device)[None] >= P - prompt_len).long(),
        "suffix_ids": right(suffixes, pad),
        "suffix_mask": suffix_mask,
        "loss_mask": suffix_mask * (column > 0),
        "score_mask": right(scores, 0),
    }


def supervised_tokens(items, remove):
    """Number of loss tokens in a list of encoded examples."""
    return sum(
        len(it["answer"]) + (0 if remove == "all" else sum(map(len, it["steps"][remove:]))) for it in items
    )


def epoch_order(n, seed, stage, epoch):
    """Example order. Depends on seed, stage and epoch only, so every arm sees the same batches."""
    return np.random.default_rng([seed, stage, epoch]).permutation(n)


# --------------------------------------------------------------------------------------------- scoring

NUMBER = re.compile(r"[+-]?(?=\.?\d)(?:\d{1,3}(?:,\d{3})+|\d*)(?:\.\d*)?")
ENTITY = re.compile(r"\bis an? (\w+)\s*\.?")


def parse_answer(text, dataset):
    """Answer after the last delimiter: Decimal for GSM8K, entity string for ProsQA, None if malformed."""
    if "###" not in text:
        return None
    tail = " ".join(text.rsplit("###", 1)[1].split())
    if dataset == "prosqa":
        match = ENTITY.search(tail)
        return match.group(1) if match and match.end() == len(tail) else None
    return Decimal(tail.replace(",", "")) if NUMBER.fullmatch(tail) else None


def score(text, finished, gold, dataset):
    """Status and correctness of one generation. `text` holds generated tokens only."""
    prediction = parse_answer(text, dataset)
    status = "truncated" if not finished else "malformed" if prediction is None else "ok"
    correct = status == "ok" and prediction == parse_answer(DELIMITER + gold, dataset)
    return {"prediction": None if prediction is None else str(prediction), "status": status, "correct": correct}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["gsm_aug", "prosqa", "gsm_original"])
    parser.add_argument("--source", help="folder holding the released JSON files, or a local gsm8k copy")
    args = parser.parse_args()
    if args.dataset != "gsm_original" and not args.source:
        parser.error("--source is required for the Coconut release files")
    prepare(args.dataset, args.source)
