"""MultiWOZ 2.4 and Schema-Guided Dialogue (SGD, DSTC8) as streams of user turns: parsing, questions, episodes, batches and scores.

    python -m recall.dialogue sgd      # writes records/recall/sgd/{train,val,test}.jsonl, fields.json and summary.json, or the same for multiwoz24

Needs multiwoz24/{data,valListFile,testListFile}.json and sgd/{train,dev,test}/ under a datasets folder. `scripts/run_online.sh prepare`
downloads both releases at pinned commits.

The writer gets the first user utterance, and at every later user turn the system utterance before it and that user turn, both with their
speaker. Nothing else reaches it: no service, dialogue act, API result, label or question. A question names the service and the field. All
questions of a turn are read from the memory after that turn. A field without a value has the answer `none`.

Two references keep no memory between the turns. At every user turn they write a new vector: `last_exchange` from what the others get at this turn,
`whole_dialogue` from everything that has been said so far.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import accumulate

from backbone import load_tokenizer
from config import find_asset, find_model, write_rows
from recall import data
from recall.data import SPLITS, Episode, Query, pad_rows, read_side
from recall.model import REFERENCES
from recall.text import ANSWER_LIMIT, ASK
from third_party.schema_guided_dst import metrics

MULTIWOZ, SGD = "multiwoz24", "sgd"
DIALOGUES = (MULTIWOZ, SGD)
RELEASE = {"train": "train", "val": "dev", "test": "test"}  # what SGD calls the splits
NONE = "none"  # the answer of a field without a value
ABSENT = ("", "not mentioned", NONE)  # how MultiWOZ writes that

# The 30 fields of MultiWOZ: {domain: {part of the metadata: {key: words of the question}}}. A tracked `book` field is called "<domain>-book <key>".
FIELDS = {
    "attraction": {"semi": {"area": "area", "name": "name", "type": "type"}},
    "hotel": {"semi": {"area": "area", "internet": "internet", "name": "name", "parking": "parking", "pricerange": "price range", "stars": "stars",
                       "type": "type"},
              "book": {"day": "booking day", "people": "booking people", "stay": "booking stay"}},
    "restaurant": {"semi": {"area": "area", "food": "food", "name": "name", "pricerange": "price range"},
                   "book": {"day": "booking day", "people": "booking people", "time": "booking time"}},
    "taxi": {"semi": {"arriveBy": "arrive by", "departure": "departure", "destination": "destination", "leaveAt": "leave at"}},
    "train": {"semi": {"arriveBy": "arrive by", "day": "day", "departure": "departure", "destination": "destination", "leaveAt": "leave at"},
              "book": {"people": "booking people"}},
}
PLACES = {f"{domain}-{'book ' if part == 'book' else ''}{key}": (domain, part, key, words)
          for domain, parts in FIELDS.items() for part, keys in parts.items() for key, words in keys.items()}


# ----------------------------------------------------------------------------------------------- reading the releases


def squeeze(text):
    return " ".join(text.split())


def clean(text):
    """The normalization of MultiWOZ values, the same for annotations and answers: lower case and single spaces."""
    return squeeze(text.lower())


def variants(value):
    """Accepted answers of a MultiWOZ annotation, in its order. `|`, `<` and `>` separate alternatives. Empty if the field has no value."""
    return [v for v in dict.fromkeys(clean(v) for v in re.split(r"[|<>]", value or "")) if v not in ABSENT]


def multiwoz_rows(folder):
    """{split: dialogues}. The state after a user turn stands in the metadata of the system turn that follows, whose text belongs to the next write."""
    listed = {name: split for split in ("val", "test") for name in (folder / f"{split}ListFile.json").read_text().split()}
    rows = {split: [] for split in SPLITS}
    for name, dialogue in json.loads((folder / "data.json").read_text()).items():
        log, turns = dialogue["log"], []
        assert len(log) % 2 == 0, name
        for i in range(0, len(log), 2):
            after = log[i + 1]["metadata"]
            state = {field: variants(after.get(domain, {}).get(part, {}).get(key)) for field, (domain, part, key, _) in PLACES.items()}
            turns.append({"index": i, "system": squeeze(log[i - 1]["text"]) if i else None, "user": squeeze(log[i]["text"]),
                          "frames": {MULTIWOZ: {field: found for field, found in state.items() if found}}})
        split = listed.get(name, "train")
        rows[split].append({"id": name, "split": split, "turns": turns})
    return rows


def sgd_rows(folder):
    """{split: dialogues}, with one frame for every service that the user turn is annotated with. All spellings of a value are kept."""
    rows = {split: [] for split in SPLITS}
    for split, name in RELEASE.items():
        for path in sorted((folder / name).glob("dialogues_*.json")):
            for dialogue in json.loads(path.read_text()):
                said, turns = dialogue["turns"], []
                assert [t["speaker"] for t in said] == ["USER", "SYSTEM"] * (len(said) // 2) + ["USER"] * (len(said) % 2), dialogue["dialogue_id"]
                for i in range(0, len(said), 2):
                    frames = {f["service"]: f["state"]["slot_values"] for f in said[i]["frames"]}
                    assert len(frames) == len(said[i]["frames"]), dialogue["dialogue_id"]
                    turns.append({"index": i, "system": squeeze(said[i - 1]["utterance"]) if i else None, "user": squeeze(said[i]["utterance"]), "frames": frames})
                rows[split].append({"id": dialogue["dialogue_id"], "split": split, "turns": turns})
    return rows


def multiwoz_fields(folder):
    """{split: {service: slots of the scorer and the question of every field}}. MultiWOZ asks for the same 30 fields at every turn."""
    service = {"slots": [{"name": field, "is_categorical": False} for field in PLACES], "questions": {f: f"{place[0]}: {place[3]}" for f, place in PLACES.items()}}
    return {split: {MULTIWOZ: service} for split in SPLITS}


def sgd_fields(folder):
    """The same for SGD. A service is asked for the required and optional slots of all its intents, whichever intent is active."""
    out = {}
    for split, name in RELEASE.items():
        out[split] = {}
        for service in json.loads((folder / name / "schema.json").read_text()):
            tracked = {slot for intent in service["intents"] for slot in [*intent["required_slots"], *intent["optional_slots"]]}
            out[split][service["service_name"]] = {
                "slots": [{k: slot[k] for k in ("name", "is_categorical")} for slot in service["slots"]],
                "questions": {slot["name"]: f"{service['service_name']}: {slot['description']}" for slot in service["slots"] if slot["name"] in tracked}}
    return out


def load_fields(task):
    return json.loads((data.FOLDER / task / "fields.json").read_text())


# ------------------------------------------------------------------------------------------------ what changes in a turn


def same_value(a, b):
    """Two annotations share an accepted spelling, up to case and spaces."""
    return bool({clean(v) for v in a} & {clean(v) for v in b})


def frame_changes(row):
    """What each frame of a dialogue does to the last state of its service: {(turn, service): {kind: fields}}.

    kept, changed: had a value before and still has it, or has another one. new: never had one before. again: had one earlier, but not in
    the last frame. gone: has none any more. A frame `qualifies` if it keeps and fills fields and does nothing else.
    """
    last, ever, out = defaultdict(dict), defaultdict(set), {}
    for turn in row["turns"]:
        for service, state in turn["frames"].items():
            before = last[service]
            found = {"kept": [f for f in state if f in before and same_value(state[f], before[f])], "new": [f for f in state if f not in ever[service]]}
            found |= {"changed": [f for f in state if f in before and f not in found["kept"]],
                      "again": [f for f in state if f not in before and f in ever[service]], "gone": [f for f in before if f not in state]}
            found["qualifies"] = bool(found["kept"] and found["new"]) and not (found["changed"] or found["again"] or found["gone"])
            out[turn["index"], service] = found
            last[service] = state
            ever[service] |= set(state)
    return out


# ------------------------------------------------------------------------------------------------------------ scores


def parse_answer(task, text):
    """The value that a decoded answer stands for. MultiWOZ values are compared after `clean`, the SGD scorer does its own normalization."""
    return clean(text) if task == MULTIWOZ else text.strip()


def score_frame(task, service, gold, predicted):
    """(joint score, {field: score}) of one frame. gold holds the accepted spellings of the active fields, predicted one string for each field
    that was not answered with `none`. `service` is its entry in fields.json.

    MultiWOZ: a field is right if the answer is an accepted value, or `none` where there is none. SGD: the official scorer, with partial credit for
    values that are not from a list.
    """
    if task == MULTIWOZ:
        each = {f: float(predicted[f] in gold.get(f, ()) if f in predicted else f not in gold) for f in service["questions"]}
        return float(all(each.values())), each
    answers = {f: [text] for f, text in predicted.items()}
    each = metrics.compare_slot_values(gold, answers, service, use_fuzzy_match=True)[0]
    joint = metrics.get_average_and_joint_goal_accuracy({"state": {"slot_values": gold}}, {"state": {"slot_values": answers}}, service, use_fuzzy_match=True)
    return float(joint[metrics.JOINT_GOAL_ACCURACY]), dict(zip((slot["name"] for slot in service["slots"]), each))


# ---------------------------------------------------------------------------------------------------- episodes and batches


def turn_text(turn):
    """What the writer receives for one user turn. The first one has no system utterance before it."""
    return f"User: {turn['user']}" if turn["system"] is None else f"System: {turn['system']}\nUser: {turn['user']}"


def heard(said, t, arm, newline):
    """(document, events) of the writer at a user turn, with t turns before it. The references have no events, only one write. The longest dialogue
    of both releases has 998 tokens, so all of it fits into one pass."""
    if arm == "last_exchange":
        return said[t], {}
    if arm == "whole_dialogue":
        return said[0] + [token for later in said[1 : t + 1] for token in newline + later], {}
    return said[0], {i: said[i] for i in range(1, t + 1)}


def dialogue_episodes(tok, task, rows, fields, arm=None):
    """One list per dialogue with an episode for every user turn t. Each is a prefix of the same stream: the first utterance is its document, and
    transition t brings user turn t + 1. Its queries are all fields of the services of turn t, which are its last turn's. `arm` only matters for the
    references, whose episodes have a text of their own instead."""
    encoded, newline = iter(tok([turn_text(t) for row in rows for t in row["turns"]])["input_ids"]), tok("\n")["input_ids"]

    @lru_cache(maxsize=None)
    def question(split, service, field):
        return tok(fields[split][service]["questions"][field] + ASK)["input_ids"]

    @lru_cache(maxsize=None)
    def query(split, service, field, value):
        return Query(field, question(split, service, field), tok(" " + value.strip())["input_ids"] + [tok.eos_token_id], {"service": service})

    out = []
    for row in rows:
        said, split = [next(encoded) for _ in row["turns"]], row["split"]
        writes = [heard(said, t, arm, newline) for t in range(len(said))]
        out.append([Episode(f"{row['id']}-{turn['index']}", row["id"], split, task, document,
                            [query(split, service, field, state[field][0] if field in state else NONE)
                             for service, state in turn["frames"].items() for field in fields[split][service]["questions"]],
                            events, meta={"turn": turn["index"]}) for (document, events), turn in zip(writes, row["turns"])])
    return out


def turns_of(episode):
    return 1 + len(episode.events)


def write_parts(chunk, limit):
    """Prefixes in parts of at most `limit` padded writer tokens, the ones with most turns first. In a part, each turn is as wide as its longest text,
    and only the prefixes that have this turn take part in it. If all of them have a single write, the ones with most tokens come first."""
    part, rows, widths = [], [], []
    size = turns_of if any(e.events for e in chunk) else lambda e: len(e.document)
    for e in sorted(chunk, key=size, reverse=True):
        sizes = [len(e.document) + 1, *(len(e.events[t]) + 1 for t in range(1, turns_of(e)))]
        if not part:
            rows, widths = [0] * len(sizes), [0] * len(sizes)
        more, wider = [n + (t < len(sizes)) for t, n in enumerate(rows)], [max(w, sizes[t]) if t < len(sizes) else w for t, w in enumerate(widths)]
        if part and sum(n * w for n, w in zip(more, wider)) > limit:
            yield part
            part, more, wider = [], [1] * len(sizes), sizes
        part, rows, widths = [*part, e], more, wider
    yield part


def stream_batch(groups, marker_ids, pad, device="cpu"):
    """A batch of dialogues. Each group holds prefixes of one dialogue, which is written once, as the longest of them.

    Returns the arguments of `write_turns`, and one (row of the memory, prefix, query) for every question. A prefix is read after its own last turn.
    """
    groups = sorted(groups, key=lambda g: -max(map(turns_of, g)))
    longest = [max(g, key=turns_of) for g in groups]
    turns = [turns_of(e) for e in longest]
    first_row = [0, *accumulate(sum(k >= t for k in turns) for t in range(1, turns[0]))]  # of the memories after turn 1, 2, ...
    document = pad_rows([e.document + [marker_ids[0]] for e in longest], "left", pad, device)
    events = {t: pad_rows([e.events.get(t, []) for e in longest], "left", pad, device) for t in range(1, turns[0])}
    asked = [(first_row[turns_of(e) - 1] + i, e, q) for i, g in enumerate(groups) for e in g for q in e.queries]
    return {"document": document[0], "document_mask": document[1], "events": events, "turns": turns}, asked


def read_parts(asked, marker_ids, pad, limit, device="cpu", answers=True):
    """The questions of a batch in parts of at most `limit` padded tokens, similar lengths together. `rows` says which questions a part holds.
    Without answers, a part leaves room for the longest one that is decoded."""
    width = lambda i: 2 + len(asked[i][2].tokens) + (len(asked[i][2].answer) if answers else ANSWER_LIMIT)  # with the memory and <eot>
    order, first = sorted(range(len(asked)), key=width), 0
    for end in range(1, len(order) + 1):
        if end == len(order) or (end + 1 - first) * width(order[end]) > limit:
            rows = order[first:end]
            yield {"rows": rows, **read_side([(asked[i][0], 1 / len(asked[i][1].queries), asked[i][2]) for i in rows], marker_ids[1], pad, device, answers)}
            first = end


# ------------------------------------------------------------------------------------------------------- preparation


def summarize(task, rows, fields):
    """Counts of one split. `qualifying` frames keep and fill fields and do nothing else."""
    frames = [(row, turn, service, state) for row in rows for turn in row["turns"] for service, state in turn["frames"].items()]
    changes = [found for row in rows for found in frame_changes(row).values()]
    turns = Counter(len(row["turns"]) for row in rows)
    out = {"dialogues": len(rows), "user_turns": sum(n * k for n, k in turns.items()), "most_user_turns": max(turns), "frames": len(frames),
           "questions": sum(len(fields[service]["questions"]) for _, _, service, _ in frames), "active_fields": sum(len(state) for *_, state in frames),
           "frames_without_a_value": sum(not state for *_, state in frames), "turns_with_two_services": sum(len(t["frames"]) > 1 for row in rows for t in row["turns"]),
           "qualifying_frames": sum(c["qualifies"] for c in changes), "dialogues_with_one": sum(any(c["qualifies"] for c in frame_changes(row).values()) for row in rows)}
    out |= {f"fields_{kind}": sum(len(c[kind]) for c in changes) for kind in ("kept", "new", "changed", "again", "gone")}
    out["score_of_answering_none_everywhere"] = sum(score_frame(task, fields[service], state, {})[0] for _, _, service, state in frames) / len(frames)
    return out


def prepare(task, tok):
    needed, read, describe = {MULTIWOZ: ("data.json", multiwoz_rows, multiwoz_fields), SGD: ("train/schema.json", sgd_rows, sgd_fields)}[task]
    path = find_asset("datasets", f"{task}/{needed}")
    if path is None:
        raise SystemExit(f"{task}/{needed} not found. Run: bash scripts/run_online.sh prepare")
    folder = path.parents[needed.count("/")]
    rows, fields = read(folder), describe(folder)
    summary = {"task": task, "fields_asked": {split: sum(len(s["questions"]) for s in services.values()) for split, services in fields.items()}}
    for split in SPLITS:
        write_rows(data.FOLDER / task / f"{split}.jsonl", rows[split])
        episodes = dialogue_episodes(tok, task, rows[split], fields)
        lengths = {"write": [len(t) for d in episodes for t in (d[-1].document, *d[-1].events.values())],
                   "question": [len(q.tokens) for d in episodes for e in d for q in e.queries], "answer": [len(q.answer) for d in episodes for e in d for q in e.queries]}
        summary[split] = summarize(task, rows[split], fields[split]) | {
            "tokens_mean_and_most": {k: [round(sum(v) / len(v), 2), max(v)] for k, v in lengths.items()},
            "answers_too_long_to_decode": sum(n > ANSWER_LIMIT for n in lengths["answer"])}
    example = dialogue_episodes(tok, task, rows["val"][:1], fields)[0][min(2, len(rows["val"][0]["turns"]) - 1)]
    summary["example"] = {"document": tok.decode(example.document), "events": {t: tok.decode(e) for t, e in example.events.items()},
                          "queries": [tok.decode(q.tokens + q.answer) for q in example.queries]}
    (data.FOLDER / task / "fields.json").write_text(json.dumps(fields, indent=1) + "\n")
    (data.FOLDER / task / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in DIALOGUES:
        raise SystemExit(__doc__)
    prepare(sys.argv[1], load_tokenizer(find_model("gpt2")))


if __name__ == "__main__":
    main()
