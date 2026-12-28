"""Natural single-hop questions: SQuAD 1.1 with the question delayed until after the write, and counterfactual pairs.

    python -m recall.text      # writes records/recall/{short_squad,short_squad_d2,squad_paragraph}/{train,val,test,pairs}.jsonl

Needs squad/{train,dev}-v1.1.json under a datasets folder, and for the pairs faithfulness-qa/faithfulness_qa_squad_*.jsonl.
`scripts/run_recall.sh prepare-text` downloads both. Whole articles are assigned to training, validation or counterfactual pairs
before anything else happens, so no article is on two sides. The official development set is the ordinary test set.
"""

import json
import re
import string
from collections import Counter

import numpy as np

from backbone import load_tokenizer
from config import find_asset, find_model, write_rows
from recall.data import DATA_SEED, FOLDER, Episode, Query

VARIANTS = ("short_squad", "short_squad_d2", "squad_paragraph")
SHARES = {"train": 0.8, "val": 0.1, "pairs": 0.1}  # of the articles of SQuAD train
ASK = "\nAnswer:"
ANSWER_LIMIT = 32  # new tokens at generation, including EOS. Longer training answers are left out
LENGTH_LIMIT = 1024 - 12 - 2  # positions left for document, question and answer next to 12 slots, <bot> and <eot>


# ---------------------------------------------------------------------------------------------------- scoring


def normalize(text):
    """The official SQuAD 1.1 normalization: lower case, no punctuation, no articles, single spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact(text, references):
    return max(float(normalize(text) == normalize(r)) for r in references)


def f1(text, references):
    def one(reference):
        got, gold = normalize(text).split(), normalize(reference).split()
        same = sum((Counter(got) & Counter(gold)).values())
        return 2 * same / (len(got) + len(gold)) if same else 0.0

    return max(map(one, references))


# -------------------------------------------------------------------------------------------------- sentences

_ABBREVIATION = re.compile(
    r"\b(?:(?:[A-Za-z]\.)*[A-Za-z]|Mr|Mrs|Ms|Dr|Prof|Rev|Gen|Col|Lt|Sgt|Capt|Gov|Sen|Rep|St|Mt|Ft|Jr|Sr|No|Nos|Vol|vol|pp|Fig|Inc|Ltd|Co|Corp|"
    r"Bros|vs|cf|ca|fl|approx|est|etc|al|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec|Ave|Blvd|Univ|Dept|lit|trans)$")
_END = re.compile(r"[.!?][\"'”’)\]]*(?:\[[^\]]{1,30}\])*(?=\s+[\"'“‘(\[]*[A-Z0-9])")


def sentences(text):
    """(start, end) of every sentence. A full stop after a known abbreviation, a single letter or an acronym does not end one."""
    spans, start = [], 0
    for end in _END.finditer(text):
        if text[end.start()] == "." and _ABBREVIATION.search(text[start : end.start()]):
            continue
        spans.append((start, end.end()))
        start = end.end() + len(text[end.end():]) - len(text[end.end():].lstrip())
    return spans + [(start, len(text.rstrip()))] if start < len(text.rstrip()) else spans


def evidence(context, start, answer):
    """The sentence that holds the annotated span, or None if the span crosses a boundary. Never searches for the answer text."""
    return next(((a, b) for a, b in sentences(context) if a <= start and start + len(answer) <= b), None)


# ------------------------------------------------------------------------------------------- reading the sources


def read_squad(path):
    """One dict per question. `answers` keeps every distinct reference, `span` is the first annotation."""
    out = []
    for article in json.loads(path.read_text())["data"]:
        for n, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                first = qa["answers"][0]
                assert paragraph["context"][first["answer_start"] :].startswith(first["text"]), qa["id"]
                out.append({
                    "id": qa["id"], "article": article["title"], "paragraph": f"{article['title']}/{n}", "context": paragraph["context"],
                    "question": qa["question"].strip(), "answers": list(dict.fromkeys(a["text"] for a in qa["answers"])),
                    "answer": first["text"], "start": first["answer_start"],
                })
    return out


def article_groups(articles):
    """{article: group} with fixed shares of whole articles."""
    order = np.random.default_rng([DATA_SEED, 80]).permutation(sorted(set(articles))).tolist()
    n_train, n_val = round(len(order) * SHARES["train"]), round(len(order) * SHARES["val"])
    return {a: "train" if i < n_train else "val" if i < n_train + n_val else "pairs" for i, a in enumerate(order)}


# ------------------------------------------------------------------------------------------------- the variants


def contains(text, answers):
    """Whether a normalized text holds one of the normalized answers as whole words."""
    text = f" {normalize(text)} "
    return any(f" {normalize(a)} " in text for a in answers)


def sentence_pool(questions):
    """{article: [(words, sentence)]} over all paragraphs, the source of distractors."""
    pool = {}
    for article, context in dict.fromkeys((q["article"], q["context"]) for q in questions):
        pool.setdefault(article, []).extend((len(context[a:b].split()), context[a:b]) for a, b in sentences(context))
    return pool


def distractors(rng, pool, sentence, forbidden):
    """Two other sentences of the same article with the closest lengths that hold none of the forbidden strings, or None."""
    words = len(sentence.split())
    order = sorted(rng.permutation(len(pool)).tolist(), key=lambda i: abs(pool[i][0] - words))
    chosen = []
    for i in order:
        if abs(pool[i][0] - words) > max(3, 0.25 * words):
            break
        text = pool[i][1]
        if text != sentence and text not in chosen and not contains(text, forbidden):
            chosen.append(text)
            if len(chosen) == 2:
                return chosen
    return None


def build(variant, question, rng, pool, position, forbidden=()):
    """(document, place of the evidence) for one question, or the reason why it is left out."""
    if variant == "squad_paragraph":
        return question["context"], None
    span = evidence(question["context"], question["start"], question["answer"])
    if span is None:
        return None, "answer crosses a sentence boundary"
    sentence = question["context"][slice(*span)]
    if variant == "short_squad":
        return sentence, 0
    others = distractors(rng, pool[question["article"]], sentence, [*question["answers"], *forbidden])
    if others is None:
        return None, "fewer than two distractors of similar length"
    others.insert(position, sentence)
    return " ".join(others), position


def rows_of(variant, questions, split, tok, seed):
    """Serialized questions of one split, and why the others were left out. The place of the evidence is balanced over 0, 1, 2."""
    rng, pool, rows, dropped = np.random.default_rng([DATA_SEED, 81, seed]), sentence_pool(questions), [], Counter()
    for q in questions:
        document, place = build(variant, q, rng, pool, len(rows) % 3)
        if document is not None:
            answer_tokens = len(tok(" " + q["answer"])["input_ids"])
            row = {"id": q["id"], "split": split, "article": q["article"], "paragraph": q["paragraph"], "document": document, "place": place,
                   "question": q["question"], "answer": q["answer"], "answers": q["answers"], "answer_tokens": answer_tokens}
            if split == "train" and answer_tokens >= ANSWER_LIMIT:
                place = f"answer of {ANSWER_LIMIT} tokens or more"
            elif length(tok, row) > LENGTH_LIMIT:
                place = "too long for the model"
            else:
                rows.append(row)
                continue
        dropped[place] += 1
    return rows, dropped


def length(tok, row):
    return len(tok(row["document"])["input_ids"]) + len(tok(row["question"] + ASK)["input_ids"]) + ANSWER_LIMIT


# ------------------------------------------------------------------------------------------ counterfactual pairs


def pair_rows(variant, questions, swaps, tok):
    """The same question under original and edited evidence. Every excluded row is counted by its first failed check."""
    rng, pool, rows, dropped = np.random.default_rng([DATA_SEED, 82]), sentence_pool(questions), [], Counter()
    by_id = {q["id"]: q for q in questions}
    for swap in swaps:
        q = by_id.get(swap["id"])
        if q is None:
            continue  # its article is on another side
        old, new = swap["original_entity"], swap["replacement_entity"]
        if swap["original_context"] != q["context"] or swap["question"].strip() != q["question"] or swap["original_answer"] not in q["answers"]:
            dropped["does not match its SQuAD question"] += 1
        elif q["context"].replace(old, new) != swap["modified_context"]:
            dropped["edited text is not a plain replacement"] += 1
        elif normalize(swap["original_answer"]) != normalize(old) or normalize(swap["faithful_answer"]) != normalize(new):
            dropped["answer is more than the replaced entity"] += 1
        elif normalize(old) == normalize(new) or not normalize(new):
            dropped["answers do not differ"] += 1
        else:
            document, place = build(variant, q, rng, pool, len(rows) % 3, forbidden=(old, new))
            if document is None:
                dropped[place] += 1
                continue
            edited = document.replace(old, new)
            if not contains(document, [old]) or contains(document, [new]) or not contains(edited, [new]) or contains(edited, [old]):
                dropped["evidence does not support exactly one answer"] += 1
                continue
            row = {"id": q["id"], "split": "pairs", "article": q["article"], "paragraph": q["paragraph"], "question": q["question"],
                   "original": {"document": document, "answer": swap["original_answer"]},
                   "edited": {"document": edited, "answer": swap["faithful_answer"]}, "entity_type": swap["entity_type"], "place": place}
            if max(length(tok, row | row[w]) for w in ("original", "edited")) > LENGTH_LIMIT:
                dropped["too long for the model"] += 1
            else:
                rows.append(row)
    return rows, dropped


# --------------------------------------------------------------------------------------------------- episodes


def text_query(tok, row):
    answer = tok(" " + row["answer"].strip())["input_ids"] + [tok.eos_token_id]
    return Query("question", tok(row["question"] + ASK)["input_ids"], answer, {"id": row["id"]})


def text_episode(tok, rows):
    """One write and the questions of `rows`, which share a document."""
    first = rows[0]
    return Episode(first["id"], first["article"], first["split"], "text", tok(first["document"])["input_ids"], [text_query(tok, r) for r in rows])


def by_document(rows):
    """Rows with the same document, in order of first appearance."""
    groups = {}
    for r in rows:
        groups.setdefault(r["document"], []).append(r)
    return list(groups.values())


# ------------------------------------------------------------------------------------------------- preparation


def coverage(rows, dropped):
    short = sum(r["answer_tokens"] <= 3 for r in rows) if rows and "answer_tokens" in rows[0] else None
    return {"kept": len(rows), "left_out": dict(dropped), "articles": len({r["article"] for r in rows}), "answers_of_1_to_3_tokens": short}


def main():
    tok = load_tokenizer(find_model("gpt2"))
    paths = {s: find_asset("datasets", f"squad/{s}-v1.1.json") for s in ("train", "dev")}
    if None in paths.values():
        raise SystemExit("squad/train-v1.1.json and squad/dev-v1.1.json not found. Run: bash scripts/run_recall.sh prepare-text")
    train, dev = read_squad(paths["train"]), read_squad(paths["dev"])
    group = article_groups(q["article"] for q in train)
    sides = {s: [q for q in train if group[q["article"]] == s] for s in SHARES} | {"test": dev}
    swaps = []
    for part in ("train", "dev", "test"):  # the supplied split is by question, so it is ignored
        path = find_asset("datasets", f"faithfulness-qa/faithfulness_qa_squad_{part}.jsonl")
        swaps += [json.loads(line) for line in open(path)] if path else []
    if not swaps:
        print("no counterfactual pairs: faithfulness-qa/faithfulness_qa_squad_*.jsonl not found")
    for variant in VARIANTS:
        summary = {"variant": variant, "data_seed": DATA_SEED, "questions_before_filtering": {s: len(q) for s, q in sides.items()}}
        for seed, split in enumerate(("train", "val", "test")):
            rows, dropped = rows_of(variant, sides[split], split, tok, seed)
            write_rows(FOLDER / variant / f"{split}.jsonl", rows)
            summary[split] = coverage(rows, dropped)
        rows, dropped = pair_rows(variant, sides["pairs"], swaps, tok)
        write_rows(FOLDER / variant / "pairs.jsonl", rows)
        summary["pairs"] = coverage(rows, dropped)
        (FOLDER / variant / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
