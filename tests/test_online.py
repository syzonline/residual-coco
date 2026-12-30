"""The online study on a tiny GPT-2: transitions of the baselines, one write per user turn, no look into the future, parsing and scoring of the
two dialogue sets, and the paired conditions of the new Series documents."""

import json
import sys
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from recall import data, dialogue, evaluate, runs, train
from recall.data import collate, series_episode
from recall.dialogue import MULTIWOZ, SGD, dialogue_episodes, frame_changes, read_parts, score_frame, stream_batch, turns_of, variants
from recall.model import BLEND_ARMS, ONLINE_ARMS, REFERENCES, Method, RecallModel
from recall.runs import folder
from test_checks import BOT, EOT, LATENT, PAD, gpt2  # noqa: F401, a fixture
from test_recall import MARKERS, POOLS, logits, runs_of, small  # noqa: F401, a fixture
from test_recall import episodes as two_documents

CORE = ("coconut", "residual", *ONLINE_ARMS)  # the five arms of the study
CPU = {"precision": "fp32", "eval_batch": 2, "eval_columns": 400, "read_tokens": 60, "micro_batch": 64}


@pytest.fixture
def model(gpt2):  # noqa: F811
    return RecallModel(gpt2, gated=True).eval()


class Letters:
    """One token per character, folded into the tiny vocabulary."""

    pad_token_id, eos_token_id = PAD, 1

    def __call__(self, text):
        one = lambda string: [ord(c) % 57 + 2 for c in string]
        return {"input_ids": one(text) if isinstance(text, str) else [one(t) for t in text]}

    def decode(self, ids):
        return "".join(chr(i + 40) for i in ids)


SERVICES = {"Eat_1": {"slots": [{"name": n, "is_categorical": c} for n, c in (("city", False), ("open", True), ("phone", False))],
                      "questions": {"city": "Eat_1: city", "open": "Eat_1: open"}},
            "Go_1": {"slots": [{"name": n, "is_categorical": False} for n in ("to", "at")], "questions": {"to": "Go_1: to", "at": "Go_1: at"}}}
FIELDS = {split: SERVICES for split in data.SPLITS}


def turn(i, system, user, **frames):
    return {"index": 2 * i, "system": system, "user": user, "frames": {{"eat": "Eat_1", "go": "Go_1"}[k]: v for k, v in frames.items()}}


def talks(split="val"):
    """Three dialogues with 4, 1 and 3 user turns. The first one switches the service and has a turn with both."""
    return [
        {"id": "a", "split": split, "turns": [
            turn(0, None, "food in Rome", eat={"city": ["Rome"]}), turn(1, "ok?", "open now", eat={"city": ["rome", "Roma"], "open": ["True"]}),
            turn(2, "found", "bus there at 5", eat={"city": ["Rome"], "open": ["True"]}, go={"to": ["Rome"], "at": ["5", "five"]}),
            turn(3, "sure", "make it 6", go={"to": ["Rome"], "at": ["6"]})]},
        {"id": "b", "split": split, "turns": [turn(0, None, "hi", go={})]},
        {"id": "c", "split": split, "turns": [turn(0, None, "a bus", go={}), turn(1, "to?", "Oslo", go={"to": ["Oslo"]}), turn(2, "when?", "at 9", go={"to": ["Oslo"], "at": ["9"]})]},
    ]


def made(split="val"):
    return dialogue_episodes(Letters(), SGD, talks(split), FIELDS)


# ------------------------------------------------------------------------------------------------ the three baselines


def last_output(model, inputs):
    """z at the last position of one unpadded row of input vectors, straight from the Hugging Face model."""
    kept, hf = [], model.backbone.hf
    hook = hf.transformer.ln_f.register_forward_pre_hook(lambda module, args: kept.append(args[0]))
    hf.transformer(inputs_embeds=torch.stack(inputs)[None], use_cache=False)
    hook.remove()
    return kept[0][0, -1]


@pytest.mark.parametrize("arm", CORE)
def test_transitions_by_hand(model, arm):
    with torch.no_grad():  # a gate that is not constant
        model.gate.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(1))
        model.gate.bias.normal_(0, 1, generator=torch.Generator().manual_seed(2))
    N, E, wpe = model.backbone.final_norm, model.backbone.hf.transformer.wte.weight, model.backbone.hf.transformer.wpe.weight
    todo = two_documents()
    for row, e in enumerate(todo):
        batch = collate(todo, MARKERS, PAD)["write"]
        memory = model.write(Method(arm, "state"), **batch, budgets=(5,))[5].vectors[row, 0]
        s = last_output(model, [E[i] for i in [*e.document, BOT]])
        u = N(s)
        for t in range(1, 5):
            event = [E[i] for i in e.events.get(t, [])]
            x = u if arm in BLEND_ARMS else N(s)
            z = last_output(model, [x, *event, x] if arm == "online_rmt" else [*event, x])
            if arm == "residual":
                s = s + (z - x - wpe[len(event)])
            elif arm in BLEND_ARMS:
                v = N(z)
                g = torch.sigmoid(model.gate.weight @ torch.cat([u, v]) + model.gate.bias) if arm == "gated_blend" else 0.5
                u = (1 - g) * u + g * v
            else:
                s = z
        assert_close(memory, u if arm in BLEND_ARMS else N(s), atol=1e-4, rtol=1e-4)


def test_a_blend_with_all_weight_on_the_new_vector_is_coconut(model):
    batch, talk = collate(two_documents(), MARKERS, PAD), stream_batch(made(), MARKERS, PAD)[0]
    coconut = Method("coconut", "state")
    want = [logits(model, coconut, batch, K) for K in (1, 2, 6)] + [model.write_turns(coconut, **talk).vectors]
    got = lambda method: [logits(model, method, batch, K) for K in (1, 2, 6)] + [model.write_turns(method, **talk).vectors]
    assert all(torch.equal(a, b) for a, b in zip(got(Method("fixed_blend", "state", mix=1.0)), want))
    half = got(Method("fixed_blend", "state"))
    assert all(torch.equal(a, b) for a, b in zip(got(Method("gated_blend", "state")), half))  # the untrained gate is one half everywhere
    assert torch.equal(half[0], want[0]) and not any(torch.allclose(a, b) for a, b in zip(half[1:], want[1:]))
    with torch.no_grad():
        model.gate.bias.fill_(100)
    assert all(torch.equal(a, b) for a, b in zip(got(Method("gated_blend", "state")), want))


def test_the_gate_is_added_to_one_arm_and_must_be_in_its_file(small, tmp_path):  # noqa: F811
    run, config = small
    path = config("series_online", "series", "[6]", "[]", "[6]")
    path.write_text(path.read_text().replace("state: [residual]", f"state: [{', '.join(ONLINE_ARMS)}]"))
    size, about = {}, {}
    for arm in ONLINE_ARMS:
        run(train, path, "state", arm)
        out = folder(runs.load(path), "state", arm, 17)
        about[arm], weights = json.loads((out / "run.json").read_text()), torch.load(out / "best.pt", weights_only=True)
        size[arm] = {n for n in weights if n.startswith("gate.")}
    assert size == {"online_rmt": set(), "gated_blend": {"gate.weight", "gate.bias"}, "fixed_blend": set()}
    assert [about[a]["blend_gate_parameters"] for a in ONLINE_ARMS] == [0, 64 * 32 + 32, 0]
    out = folder(runs.load(path), "state", "gated_blend", 17)
    weights = torch.load(out / "best.pt", weights_only=True)
    assert weights["gate.weight"].abs().max() > 0 and weights["gate.bias"].abs().max() > 0
    loaded = runs.load_trained(runs.load(path), "state", "gated_blend", 17)[0]
    assert torch.equal(loaded.gate.weight, weights["gate.weight"])
    torch.save({n: w for n, w in weights.items() if n != "gate.bias"}, out / "best.pt")
    with pytest.raises(RuntimeError, match="gate.bias"):
        runs.load_trained(runs.load(path), "state", "gated_blend", 17)


# --------------------------------------------------------------------------------------------- one write per user turn


@pytest.mark.parametrize("arm", CORE)
def test_a_stream_equals_separate_writes_of_every_prefix(model, arm, monkeypatch):
    method, groups = Method(arm, "state"), made()
    calls = runs_of(model, monkeypatch)
    write, asked = stream_batch(groups, MARKERS, PAD)
    memory = model.write_turns(method, **write)
    assert write["turns"] == [4, 3, 1] and memory.vectors.shape == (8, 1, 32)  # one vector for each of the 4 + 3 + 1 user turns
    assert [len(inputs) for inputs, *_ in calls] == [3, 2, 2, 1]  # a dialogue is gone after its last turn, and two services share a write
    row_of = {(e.group_id, turns_of(e)): row for row, e, _ in asked}
    assert sorted(row_of.values()) == list(range(8)) and len(asked) == sum(len(e.queries) for g in groups for e in g) == 18
    for e in (e for g in groups for e in g):
        alone = collate([e], MARKERS, PAD)
        want = model.write(method, **alone["write"], budgets=(turns_of(e),))[turns_of(e)]
        assert_close(memory.vectors[row_of[e.group_id, turns_of(e)]], want.vectors[0], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("arm", CORE)
def test_later_turns_and_labels_cannot_reach_a_memory(model, arm):
    """The reply to turn t, all later turns and every label may change without moving the memory after turn t by a single bit."""
    method, rows, other = Method(arm, "state"), talks(), talks()
    for t, later in enumerate(other[0]["turns"]):
        later["frames"] = {"Go_1": {"to": ["Mars"], "at": [str(t)]}}
        if t > 1:
            later |= {"system": later["system"][::-1], "user": later["user"][::-1]}  # as long as before, so that the padding stays
    first, second = (model.write_turns(method, **stream_batch(dialogue_episodes(Letters(), SGD, r, FIELDS)[:1], MARKERS, PAD)[0]).vectors for r in (rows, other))
    assert torch.equal(first[:2], second[:2]) and not torch.allclose(first[2], second[2]) and not torch.allclose(first[3], second[3])
    other[0]["turns"][1]["system"] = "??"  # the system utterance before turn 2 is part of its write
    assert not torch.allclose(first[1], model.write_turns(method, **stream_batch(dialogue_episodes(Letters(), SGD, other, FIELDS)[:1], MARKERS, PAD)[0]).vectors[1])


def test_the_writer_gets_the_utterances_and_nothing_else():
    episode, read = made()[0][3], lambda ids: "".join(chr(i) for i in ids)
    keep = lambda text: read(Letters()(text)["input_ids"])
    assert read(episode.document) == keep("User: food in Rome")
    assert {t: read(e) for t, e in episode.events.items()} == {1: keep("System: ok?\nUser: open now"), 2: keep("System: found\nUser: bus there at 5"),
                                                              3: keep("System: sure\nUser: make it 6")}
    assert [(read(q.tokens), q.answer[-1]) for q in episode.queries] == [(keep("Go_1: to\nAnswer:"), 1), (keep("Go_1: at\nAnswer:"), 1)]
    assert [read(q.answer[:-1]) for q in made()[0][2].queries] == [keep(" Rome"), keep(" True"), keep(" Rome"), keep(" 5")]  # the first spelling
    assert [read(q.answer[:-1]) for q in made()[1][0].queries] == [keep(" none")] * 2


@pytest.mark.parametrize("arm", CORE)
def test_the_gradient_is_that_of_micro_batches_by_prefix_length(model, arm):
    """Rows that leave after their own last write give the same loss and gradient as one micro-batch for each length, and the parts of the readers do not matter."""
    method, chunk = Method(arm, "state"), [e for g in made("train") for e in g]
    weight, want, params = train.answer_weight(chunk), 0.0, [p for p in model.parameters() if p.requires_grad]
    for K in sorted({turns_of(e) for e in chunk}):
        part = [e for e in chunk if turns_of(e) == K]
        loss = model(method, collate(part, MARKERS, PAD), K) / weight
        loss.backward()
        want += loss.item()
    grads = [p.grad.clone() if p.grad is not None else None for p in params]
    for write, read in ((10**6, 60), (10**6, 10**6), (150, 10**6)):
        model.zero_grad(set_to_none=True)
        loss = train.backward(model, Letters(), method, chunk, None, CPU | {"task": SGD, "read_tokens": read, "write_tokens": write})
        assert loss.item() == pytest.approx(want, rel=1e-5)
        for p, grad in zip(params, grads):
            assert (p.grad is None) == (grad is None)
            if grad is not None:
                assert_close(p.grad, grad, atol=1e-5, rtol=2e-3)
    assert (model.gate.weight.grad is not None) == (arm == "gated_blend")


def test_writer_parts_hold_every_prefix_once():
    chunk = [e for g in made() for e in g]

    def padded(part):
        write = stream_batch([[e] for e in part], MARKERS, PAD)[0]
        return write["document"].numel() + sum(sum(k > t for k in write["turns"]) * (ids.shape[1] + 1) for t, (ids, _) in write["events"].items())  # with the memory

    assert [len(p) for p in dialogue.write_parts(chunk, 10**6)] == [8] and all(len(p) == 1 for p in dialogue.write_parts(chunk, 1))
    parts = list(dialogue.write_parts(chunk, 150))
    assert 1 < len(parts) < 8 and Counter(e.episode_id for p in parts for e in p) == Counter(e.episode_id for e in chunk)
    assert all(padded(p) <= 150 or len(p) == 1 for p in parts) and all(padded([*a, b[0]]) > 150 for a, b in zip(parts, parts[1:]))  # and each one is full
    assert [turns_of(e) for p in parts for e in p] == sorted(map(turns_of, chunk), reverse=True)


def test_the_references_hear_one_exchange_or_everything():
    tok, stream, texts = Letters(), made(), [[dialogue.turn_text(t) for t in d["turns"]] for d in talks()]
    last, whole = (dialogue_episodes(tok, SGD, talks(), FIELDS, arm) for arm in REFERENCES)
    assert [[e.document for e in g] for g in last] == [tok(said)["input_ids"] for said in texts]
    assert [[e.document for e in g] for g in whole] == [[tok("\n".join(said[: t + 1]))["input_ids"] for t in range(len(said))] for said in texts]
    for group in (last, whole):  # the same questions as the stream, and a single write
        assert [[(e.episode_id, e.group_id, e.meta, e.queries) for e in g] for g in group] == [[(e.episode_id, e.group_id, e.meta, e.queries) for e in g] for g in stream]
        assert all(turns_of(e) == 1 for g in group for e in g)


@pytest.mark.parametrize("arm", REFERENCES)
def test_a_reference_writes_every_turn_on_its_own(model, arm):
    method, groups = Method(arm, "state"), dialogue_episodes(Letters(), SGD, talks(), FIELDS, arm)
    cfg = CPU | {"eval_columns": 120}
    batches = evaluate.written_together(groups, method, cfg)
    assert len(batches) > 1 and Counter(e.episode_id for b in batches for g in b for e in g) == Counter(e.episode_id for g in groups for e in g) and all(len(g) == 1 for b in batches for g in b)
    for batch in batches:
        write, asked = stream_batch(batch, MARKERS, PAD)
        together = model.write_turns(method, **write).vectors
        assert len(together) == len(batch) and [row for row, *_ in asked] == [i for i, (e,) in enumerate(batch) for _ in e.queries]
        for row, (e,) in enumerate(batch):
            text = torch.tensor([[*e.document, BOT]])
            assert_close(together[row, 0], model.backbone.norm(model.core.start(text, torch.ones_like(text)).s)[0], atol=1e-4, rtol=1e-3)
    found, counts = evaluate.stream_answers(model, Letters(), method, groups, cfg)
    assert len(found) == counts["questions"] == 18 and (counts["dialogues"], counts["writes"], counts["later_writes"]) == (3, 8, 5)
    other = evaluate.stream_answers(model, Letters(), Method("coconut", "state"), made(), CPU)[1]
    if arm == "last_exchange":  # the marker takes the place of the memory, so it reads as much as Coconut
        assert counts == other
    else:
        assert counts["first_write_tokens"] == other["first_write_tokens"] and counts["later_write_tokens"] > other["later_write_tokens"]


def test_references_only_exist_for_dialogues_under_state_access(small):  # noqa: F811
    run, config = small
    with pytest.raises(ValueError):
        Method("whole_dialogue", "full")
    with pytest.raises(SystemExit):
        run(train, config("static", "static"), "state", "last_exchange")


def test_reader_parts_hold_every_question_once():
    write, asked = stream_batch(made(), MARKERS, PAD)
    whole = list(read_parts(asked, MARKERS, PAD, 10**6))
    assert len(whole) == 1 and sorted(whole[0]["rows"]) == list(range(18)) and float(whole[0]["weight"].sum()) == pytest.approx(8)
    for answers in (True, False):
        parts = list(read_parts(asked, MARKERS, PAD, 200, answers=answers))
        assert len(parts) > 2 and sorted(i for p in parts for i in p["rows"]) == list(range(18))
        room = 1 if answers else 1 + dialogue.ANSWER_LIMIT  # the memory, and the answer that is still to come
        assert all(len(p["rows"]) == 1 or len(p["rows"]) * (p["suffix"].shape[1] + room) <= 200 for p in parts)
        for p in parts:
            for i, row, ids, mask in zip(p["rows"], p["owner"].tolist(), p["suffix"], p["suffix_mask"]):
                assert row == asked[i][0] and ids[mask.bool()].tolist() == [EOT] + asked[i][2].tokens + (asked[i][2].answer if answers else [])


# -------------------------------------------------------------------------------------------------- the two datasets


def test_multiwoz_states_follow_their_user_turn(tmp_path):
    empty = {d: {"book": {"booked": []}, "semi": {}} for d in dialogue.FIELDS}
    state = lambda **more: empty | {"hotel": {"book": {"booked": [{"name": "x"}], "day": more.get("day", ""), "people": ""}, "semi": {"area": more.get("area", "not mentioned"), "name": "none"}},
                                    "train": {"book": {"booked": [], "people": "2"} if "day" in more else {"booked": []}, "semi": {"leaveAt": "9:00>10:00  AM", "day": "dontcare"}}}
    log = [("I need  a room", {}), ("Which area?", state()), ("The Centre", {}), ("Done.", state(area="Centre|west", day="friday"))]
    logs = {name: {"goal": {}, "log": [{"text": text, "metadata": m} for text, m in log]} for name in ("A.json", "B.json", "C.json")}
    (tmp_path / "data.json").write_text(json.dumps(logs))
    (tmp_path / "valListFile.json").write_text("B.json\n")
    (tmp_path / "testListFile.json").write_text("C.json\n")
    rows = dialogue.multiwoz_rows(tmp_path)
    assert {split: [r["id"] for r in found] for split, found in rows.items()} == {"train": ["A.json"], "val": ["B.json"], "test": ["C.json"]}
    first, second = rows["test"][0]["turns"]
    train_day = {"train-leaveAt": ["9:00", "10:00 am"], "train-day": ["dontcare"]}
    assert (first["system"], first["user"], first["frames"]) == (None, "I need a room", {MULTIWOZ: train_day})
    assert (second["index"], second["system"], second["user"]) == (2, "Which area?", "The Centre")  # its own reply is not there
    assert second["frames"][MULTIWOZ] == train_day | {"hotel-area": ["centre", "west"], "hotel-book day": ["friday"], "train-book people": ["2"]}
    assert "Done." not in json.dumps(rows)
    assert len(dialogue.PLACES) == 30 and Counter(f.split("-")[0] for f in dialogue.PLACES) == {"attraction": 3, "hotel": 10, "restaurant": 7, "taxi": 4, "train": 6}
    assert not any("booked" in f for f in dialogue.PLACES) and len(set(dialogue.multiwoz_fields(None)["test"][MULTIWOZ]["questions"].values())) == 30


def test_sgd_asks_for_the_slots_of_every_intent(tmp_path):
    slot = lambda name, categorical=False: {"name": name, "description": f"The {name}", "is_categorical": categorical, "possible_values": []}
    schema = [{"service_name": "Eat_1", "description": "", "slots": [slot("city"), slot("open", True), slot("phone")],
               "intents": [{"name": "Find", "required_slots": ["city"], "optional_slots": {}, "result_slots": ["phone"]},
                           {"name": "Book", "required_slots": [], "optional_slots": {"open": "True"}, "result_slots": []}]}]
    frame = {"service": "Eat_1", "state": {"active_intent": "Find", "requested_slots": ["phone"], "slot_values": {"city": ["Rome", "Roma"]}}}
    said = [{"speaker": "USER", "utterance": "In Rome", "frames": [frame]}, {"speaker": "SYSTEM", "utterance": "Alfredo", "frames": [{"service": "Eat_1", "service_results": ["SECRET"]}]},
            {"speaker": "USER", "utterance": "Its number?", "frames": [frame]}]
    for name in ("train", "dev", "test"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "schema.json").write_text(json.dumps(schema))
        (tmp_path / name / "dialogues_001.json").write_text(json.dumps([{"dialogue_id": f"{name}_1", "services": ["Eat_1"], "turns": said}]))
    rows, fields = dialogue.sgd_rows(tmp_path), dialogue.sgd_fields(tmp_path)
    assert fields["val"]["Eat_1"]["questions"] == {"city": "Eat_1: The city", "open": "Eat_1: The open"}  # no phone, and nothing about the active intent
    assert fields["val"]["Eat_1"]["slots"] == [{"name": "city", "is_categorical": False}, {"name": "open", "is_categorical": True}, {"name": "phone", "is_categorical": False}]
    assert [r["id"] for r in rows["val"]] == ["dev_1"] and rows["val"][0]["turns"][1] == {
        "index": 2, "system": "Alfredo", "user": "Its number?", "frames": {"Eat_1": {"city": ["Rome", "Roma"]}}}
    assert not any(word in json.dumps(rows) for word in ("SECRET", "Find", "requested"))


def test_what_counts_as_kept_new_and_changed():
    found = frame_changes(talks()[0])
    assert found[0, "Eat_1"] == {"kept": [], "new": ["city"], "changed": [], "again": [], "gone": [], "qualifies": False}
    assert found[2, "Eat_1"]["kept"] == ["city"] and found[2, "Eat_1"]["new"] == ["open"] and found[2, "Eat_1"]["qualifies"]  # another case is the same value
    assert not found[4, "Eat_1"]["qualifies"] and found[4, "Eat_1"]["kept"] == ["city", "open"] and found[4, "Go_1"]["new"] == ["to", "at"]
    assert found[6, "Go_1"]["changed"] == ["at"] and not found[6, "Go_1"]["qualifies"]
    states = [{"to": ["Rome"]}, {"to": ["Rome"], "at": ["5"]}, {"to": ["Rome"]}, {"to": ["Rome"], "at": ["5"]}, {"to": ["Rome"], "at": ["5", "17:00"]}]
    later = frame_changes({"turns": [turn(i, None, "", go=s) for i, s in enumerate(states)]})
    assert [later[2 * i, "Go_1"]["qualifies"] for i in range(5)] == [False, True, False, False, False]
    assert later[4, "Go_1"]["gone"] == ["at"] and later[6, "Go_1"]["again"] == ["at"] and later[6, "Go_1"]["new"] == [] and later[8, "Go_1"]["kept"] == ["to", "at"]


def test_scores_by_hand():
    thirty = dialogue.multiwoz_fields(None)["test"][MULTIWOZ]
    gold = {"hotel-area": ["centre", "west"], "taxi-leaveAt": ["dontcare"]}
    score = lambda predicted: score_frame(MULTIWOZ, thirty, gold, predicted)
    assert score({"hotel-area": "west", "taxi-leaveAt": "dontcare"})[0] == 1 and len(score({})[1]) == 30 and sum(score({})[1].values()) == 28
    assert score({"hotel-area": "west"})[0] == 0 and score({"hotel-area": "west", "taxi-leaveAt": "dontcare", "train-day": "friday"})[0] == 0  # one too many
    assert dialogue.parse_answer(MULTIWOZ, " The  Centre ") == "the centre" and dialogue.parse_answer(SGD, " None ") == "None"
    assert variants("Cheap|moderate>cheap") == ["cheap", "moderate"] and variants("not mentioned") == variants(None) == variants("") == variants("none") == []

    eat = SERVICES["Eat_1"]
    joint, each = score_frame(SGD, eat, {"city": ["San Jose", "SJ"], "open": ["True"]}, {"city": "san jose", "open": "true"})
    assert joint == 1 and each == {"city": 1, "open": 1, "phone": 1}
    joint, each = score_frame(SGD, eat, {"city": ["San Jose"], "open": ["True"]}, {"city": "San Jos", "open": "True"})
    assert 0.8 < joint < 1 and joint == pytest.approx(each["city"])  # partial credit for a value that is not from a list
    assert score_frame(SGD, eat, {"open": ["True"]}, {"open": "Tru"})[0] == 0 and score_frame(SGD, eat, {}, {})[0] == 1
    assert score_frame(SGD, eat, {"city": ["Rome"]}, {})[0] == 0 and score_frame(SGD, eat, {}, {"city": "Rome"})[0] == 0
    assert score_frame(SGD, eat, {"open": ["None"]}, {"open": "None"})[0] == 1  # a real value of one service, unlike the answer `none`


# ----------------------------------------------------------------------------------------------------- the whole cycle


@pytest.fixture
def talking(small, monkeypatch):  # noqa: F811
    """The small workspace with a tiny dialogue set and a tokenizer for it."""
    run, config = small
    fresh = runs.build_model
    monkeypatch.setattr(runs, "build_model", lambda *args: (fresh(*args)[0], Letters()))
    for split in data.SPLITS:
        data.write_rows(data.FOLDER / SGD / f"{split}.jsonl", talks(split))
    (data.FOLDER / SGD / "fields.json").write_text(json.dumps(FIELDS))
    path = config("sgd", "sgd", "null", "[]", "[]")
    path.write_text(path.read_text().replace("state: [residual]", f"state: [{', '.join(CORE)}]").replace("eval_batch: 5", "eval_batch: 2\nwrite_tokens: 200\nread_tokens: 90\neval_columns: 300"))
    return run, path


@pytest.mark.parametrize("arm", CORE + REFERENCES)
def test_dialogues_train_and_every_frame_is_scored(talking, arm):
    run, path = talking
    run(train, path, "state", arm)
    run(evaluate, path, "state", arm, "--split", "val")
    out = folder(runs.load(path), "state", arm, 17)
    done, rows, counts = json.loads((out / "selection.json").read_text()), data.read_rows(out / "eval" / "val.jsonl"), json.loads((out / "eval" / "val_counts.json").read_text())
    assert done["episodes"] == 8 and done["updates"] == 2 and done["selected"]["score"] == pytest.approx(np.mean([r["joint"] for r in rows]))
    assert [(r["dialogue"], r["turn"], r["service"]) for r in rows] == [(d["id"], t["index"], s) for d in talks() for t in d["turns"] for s in t["frames"]]
    written = [len(e) for g in made() for e in g[-1].events.values()]
    if arm == "whole_dialogue":
        written = [len(e.document) for g in dialogue_episodes(Letters(), SGD, talks(), FIELDS, arm) for e in g[1:]]
    assert {k: counts[k] for k in ("dialogues", "writes", "later_writes", "questions", "event_tokens", "later_write_tokens")} == {
        "dialogues": 3, "writes": 8, "later_writes": 5, "questions": 18, "event_tokens": sum(written), "later_write_tokens": sum(written) + 5 * (1 + (arm == "online_rmt"))}
    assert counts["first_write_tokens"] == sum(len(g[0].document) + 1 for g in made())
    for r in rows:
        gold = next(d for d in talks() if d["id"] == r["dialogue"])["turns"][r["turn"] // 2]["frames"][r["service"]]
        assert r["joint"] == pytest.approx(score_frame(SGD, SERVICES[r["service"]], gold, r["predicted"])[0], abs=1e-5)
    with pytest.raises(SystemExit):
        run(evaluate, path, "state", arm, "--split", "fresh")


def test_answers_do_not_depend_on_the_batch(model):
    method, groups = Method("residual", "state"), made()
    together, counts = evaluate.stream_answers(model, Letters(), method, groups, CPU | {"eval_batch": 3, "eval_columns": 10**6})
    alone = {}
    for g in groups:
        alone |= evaluate.stream_answers(model, Letters(), method, [g], CPU | {"eval_columns": 100})[0]
    assert together.keys() == alone.keys() and len(together) == counts["questions"] == 18
    for key, (text, ended, nll) in together.items():
        assert (text, ended) == alone[key][:2] and nll == pytest.approx(alone[key][2], abs=2e-3)


def test_a_seed_can_be_kept_in_fp32(small, monkeypatch):  # noqa: F811
    run, config = small
    path = config("fp32", "series", "[6]", "[]", "[6]")
    path.write_text(path.read_text().replace("precision: fp32", "precision: auto\nfp32_seeds: [43]"))
    monkeypatch.setattr(runs, "DEVICE", "cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    assert [runs.load(path, seed)["precision"] for seed in (None, 17, 43)] == ["bf16", "bf16", "fp32"]
    monkeypatch.setattr(runs, "DEVICE", "cpu")
    products = torch.backends.cuda.matmul
    products.allow_tf32 = True
    run(train, path, "state", "residual")
    assert not products.allow_tf32  # FP32 means FP32, also on a GPU that offers a faster product with fewer digits
    cfg = runs.load(path) | {"precision": "bf16"}
    runs.set_products(cfg)
    assert products.allow_tf32
    runs.load_trained(cfg, "state", "residual", 17)
    assert cfg["precision"] == "fp32" and not products.allow_tf32  # as it was trained


# --------------------------------------------------------------------------------------------------- the fresh Series set


def test_fresh_documents_are_new_and_their_conditions_are_paired(small, monkeypatch, capsys):  # noqa: F811
    run, config = small
    monkeypatch.setattr(data, "HELD_OUT", data.HELD_OUT | {"fresh": 10})
    monkeypatch.setattr(data, "SERIES_LOADS", (6, 7))  # the tiny pool has 12 values, and 5 of them are new ones
    monkeypatch.setattr(sys, "argv", ["data", "fresh"])
    data.main()
    rows, others = data.load_rows("series", "fresh"), [r for task in data.TASKS for split in data.SPLITS for r in data.load_rows(task, split)]
    assert len(rows) == 20 and not {data.signature(r) for r in rows} & {data.signature(r) for r in others} and len({data.signature(r) for r in rows}) == 20
    assert Counter((r["load"], r["turns"][0]) for r in rows) == {(n, t): 2 for n in (6, 7) for t in range(1, 6)}
    assert rows == data.held_out_rows("series", POOLS, "fresh", {data.signature(r) for r in others})  # the same again from the same seed
    for r in rows:
        distinct, repeated = (series_episode(POOLS, r, 5, again=again, asked=[r["a"], r["changed"][-1]]) for again in (False, True))
        assert distinct.document == repeated.document and [q.tokens for q in distinct.queries] == [q.tokens for q in repeated.queries]
        assert distinct.events[5] == repeated.events[5] and [e[3] for e in distinct.events.values()] == [e[3] for e in repeated.events.values()] == r["new"]
        assert [q.answer for q in distinct.queries] == [q.answer for q in repeated.queries] == [[r["values"][r["a"]]], [r["new"][4]]]
        assert {e[1] for e in repeated.events.values()} == {r["keys"][r["changed"][-1]]} and len({e[1] for e in distinct.events.values()}) == 5

    path = config("series", "series", "[6]", "[]", "[6]")
    run(train, path, "state", "residual")
    run(evaluate, path, "state", "residual", "--split", "fresh")
    got = np.load(folder(runs.load(path), "state", "residual", 17) / "eval" / "fresh.npz")
    assert got["distinct.pred"].shape == (20, 7) and got["repeated.pred"].shape == (20, 2)
    assert (got["distinct.pred"][:10, 6:] == -1).all() and (got["distinct.pred"][:10, :6] >= 0).all() and (got["distinct.pred"][10:] >= 0).all()


def test_all_five_arms_of_the_series_share_their_settings():
    from config import ROOT, load_config

    old, new = (load_config(ROOT / "configs" / f"recall_{name}.yaml") for name in ("series", "series_online"))
    assert {k: old.get(k) for k in runs.TRAINING} == {k: new.get(k) for k in runs.TRAINING} and new["fp32_seeds"] == [43]
    assert set(new["arms"]["state"]) == set(ONLINE_ARMS) and {"coconut", "residual"} < set(old["arms"]["state"])
    both = [load_config(ROOT / "configs" / f"recall_{name}.yaml") for name in dialogue.DIALOGUES]
    assert [c["arms"] for c in both] == [{"state": list(CORE)}] * 2 and all(c["start"] is None and c["budgets"] is None for c in both)
    assert all((c["epochs"], c["batch_size"], c["lr"], c["warmup_frac"], c["grad_clip"], c["seeds"]) == (3, 64, 1e-4, 0.05, 1.0, [17, 29, 43]) for c in both)


def test_the_longer_training_changes_nothing_but_its_length():
    from config import ROOT, load_config

    updates = {"multiwoz24": 888, "sgd": 2578, "series_online": 1563}  # of one epoch
    for name, one in updates.items():
        short, long = (load_config(ROOT / "configs" / f"recall_{n}.yaml") for n in (name, f"{name.removesuffix('_online')}_6ep"))
        assert {k for k in short.keys() | long.keys() if short.get(k) != long.get(k)} - {"arms", "core", "references"} == {"name", "epochs", "warmup_frac", "keep_state"}
        assert long.get("references") == (None if "series" in name else {"state": list(REFERENCES)})
        assert long["epochs"] == 2 * short["epochs"] and long["arms"] == long["core"] == {"state": list(CORE)}
        assert long["epochs"] * one * long["warmup_frac"] == short["epochs"] * one * short["warmup_frac"]


def test_replaced_queries_do_not_move_the_write():
    groups = made()
    other = [[replace(e, queries=e.queries[:1]) for e in g] for g in groups]
    (a, _), (b, _) = (stream_batch(g, MARKERS, PAD) for g in (groups, other))
    assert torch.equal(a["document"], b["document"]) and all(torch.equal(a["events"][t][0], b["events"][t][0]) for t in a["events"]) and a["turns"] == b["turns"]
