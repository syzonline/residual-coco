"""Information flow of the restricted-recall study on a tiny GPT-2: what each reader can see, positions, padding, edits, scoring."""

import csv
import inspect
import json
import sys
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.testing import assert_close
from transformers import GPT2Config, GPT2LMHeadModel

from backbone import GPT2Backbone
from recall import analyze, data, evaluate, parts, removal, runs, text, train, warmup
from recall.data import CHANGES, Episode, Query, collate, edit_episode, series_episode, static_episode
from recall.model import ACCESS, CARRY_ARMS, Method, RecallModel, map_cache
from rollout import RULES, LatentReasoner
from test_checks import BOT, EOT, LATENT, PAD, gpt2  # noqa: F401, a fixture

MARKERS = (BOT, EOT, LATENT)
POOLS = {"keys": list(range(10, 26)), "values": list(range(26, 38)), "fillers": list(range(38, 56)),
         "fixed": {"map": 2, "end": 3, "head": 4, "neutral": 5, "update": 6}}
METHODS = [Method(arm, access) for access, arms in ACCESS.items() for arm in arms]
RECURRENT = [m for m in METHODS if m.arm in CARRY_ARMS]
name = lambda m: f"{m.access}-{m.arm}"


@pytest.fixture
def recall(gpt2):  # noqa: F811
    return RecallModel(gpt2, extra=6, gated=True).eval()


def episodes():
    """Two documents of different length. Only the second one gets an event, at transition 3."""
    first = Episode("a", "a", "val", "static", [7, 8, 9], [Query("q", [20, 2], [30])])
    second = Episode("b", "b", "val", "static", [10, 2, 26, 3, 11, 2, 27, 3], [Query("q", [10, 2], [26]), Query("r", [11, 12, 2], [27, 28])], {3: [6, 10, 2, 29, 3]})
    return [first, second]


def logits(model, method, batch, K, **options):
    memory = model.write(method, **batch["write"], budgets=(K,), **options)[K]
    h, _ = model.read(memory.take(batch["owner"]), batch["suffix"], batch["suffix_mask"])
    return model.backbone.lm_head(h)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def runs_of(model, monkeypatch):
    """Record (inputs, columns of the incoming cache, positions) of every forward pass."""
    calls, run = [], model.backbone.run

    def spy(inputs, cache, mask, positions):
        calls.append((inputs.detach(), 0 if cache is None else cache[0][0].shape[2], positions, mask))
        return run(inputs, cache, mask, positions)

    monkeypatch.setattr(model.backbone, "run", spy)
    return calls


# ------------------------------------------------------------------------------------------------- causality


def test_the_write_cannot_depend_on_a_query():
    assert not {"query", "queries", "suffix", "answer", "batch"} & set(inspect.signature(RecallModel.write).parameters)
    batch = collate(episodes(), MARKERS, PAD)
    assert set(batch["write"]) == {"document", "document_mask", "events"}
    changed = episodes()
    changed[1].queries = [Query("q", [15, 2], [33])]
    other = collate(changed, MARKERS, PAD)
    assert torch.equal(batch["write"]["document"], other["write"]["document"])
    assert torch.equal(batch["write"]["events"][3][0], other["write"]["events"][3][0])


def test_answer_mask_by_hand():
    batch = collate(episodes(), MARKERS, PAD)
    assert batch["suffix"].tolist() == [[EOT, 20, 2, 30, PAD, PAD], [EOT, 10, 2, 26, PAD, PAD], [EOT, 11, 12, 2, 27, 28]]
    assert batch["answer_mask"].tolist() == [[0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1]]
    assert batch["owner"].tolist() == [0, 1, 1] and batch["weight"].tolist() == [1, 0.5, 0.5]
    asked = collate(episodes(), MARKERS, PAD, answers=False)
    assert asked["suffix"].tolist() == [[PAD, EOT, 20, 2], [PAD, EOT, 10, 2], [EOT, 11, 12, 2]] and asked["answer_mask"] is None


@pytest.mark.parametrize("method", METHODS, ids=name)
def test_first_answer_logit_comes_before_the_answer(recall, method):
    todo = episodes()
    if method.arm in ("gist", "rmt"):
        todo[1].events = {}
    batch = collate(todo, MARKERS, PAD)
    got = logits(recall, method, batch, 4)
    asked = collate(todo, MARKERS, PAD, answers=False)
    memory = recall.write(method, **asked["write"], budgets=(4,))[4].take(asked["owner"])
    first = recall.next_logits(memory, asked["suffix"], asked["suffix_mask"])
    assert_close(first, torch.stack([got[0, 2], got[1, 2], got[2, 3]]), atol=1e-4, rtol=1e-4)
    out = recall.generate(memory, asked["suffix"], asked["suffix_mask"], 3, eos=1, pad=PAD)
    assert torch.equal(out[:, 0], first.argmax(-1))


# ---------------------------------------------------------------------------------------------- forbidden paths


@pytest.mark.parametrize("arm", ACCESS["state"])
def test_state_access_hands_over_one_vector_and_no_cache(recall, arm, monkeypatch):
    method, batch = Method(arm, "state"), collate(episodes(), MARKERS, PAD)
    reference = logits(recall, method, batch, 5)
    calls = runs_of(recall, monkeypatch)
    memory = recall.write(method, **batch["write"], budgets=(5,))[5]
    steps = calls[1:]  # after the document
    assert len(steps) == (0 if arm == "identity" else 4) and all(columns == 0 for _, columns, _, _ in steps)
    if arm == "online_rmt":  # the same, and x_t also stands in front
        assert [inputs.shape[1] for inputs, *_ in steps] == [2, 2, 7, 2] and all(torch.equal(inputs[:, 0], inputs[:, -1]) for inputs, *_ in steps)
        assert steps[2][2].tolist() == [[0, 0, 0, 0, 0, 0, 1], [0, 1, 2, 3, 4, 5, 6]]
    elif steps:
        assert [inputs.shape[1] for inputs, *_ in steps] == [1, 1, 6, 1]  # the event is seen once, at transition 3
        assert steps[2][2].tolist() == [[0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5]]  # local positions, x_t after its event
    assert memory.cache is None and memory.vectors.shape == (2, 1, 32) and memory.size()["memory_elements"] == 32
    calls.clear()
    recall.read(memory, batch["suffix"][:2], batch["suffix_mask"][:2])
    inputs, columns, positions, _ = calls[0]
    assert columns == 0 and torch.equal(inputs[:, 0], memory.vectors[:, 0]) and positions[0, :4].tolist() == [0, 1, 2, 3]

    start = recall.core.start  # noise in the source cache must not reach any output

    def noisy(*args):
        st = start(*args)
        st.cache = map_cache(st.cache, lambda x: x + torch.randn_like(x))
        return st

    monkeypatch.setattr(recall.core, "start", noisy)
    assert torch.equal(logits(recall, method, batch, 5), reference)


@pytest.mark.parametrize("arm", ACCESS["slot_kv"])
def test_slot_kv_holds_exactly_the_slot_columns(recall, arm):
    todo = episodes()
    if arm == "gist":
        todo[1].events = {}
    batch = collate(todo, MARKERS, PAD)
    if arm == "gist":  # full access is not an arm of Gist, but its writer is the same up to the last line
        memory = recall.write(Method(arm, "slot_kv"), **batch["write"], budgets=(4,))[4]
        assert all(k.shape[2] == v.shape[2] == 4 for k, v in memory.cache)
        return
    full = recall.write(Method(arm, "full"), **batch["write"], budgets=(2, 4))[4]
    memory = recall.write(Method(arm, "slot_kv"), **batch["write"], budgets=(2, 4))[4]
    assert full.slots == (9, 10, 16, 17) and torch.equal(full.pos, memory.pos)  # nine document columns, five event columns
    assert memory.pos.tolist() == [4 + 4, 9 + 5 + 4]
    for (k, v), (fk, fv) in zip(memory.cache, full.cache):
        assert torch.equal(k, fk[:, :, list(full.slots)]) and torch.equal(v, fv[:, :, list(full.slots)])
    assert memory.size()["memory_elements"] == 2 * 2 * 4 * 32

    ids, mask = batch["suffix"][:2], batch["suffix_mask"][:2]
    got = recall.read(memory, ids, mask)[0]
    hidden = torch.zeros_like(full.mask)
    hidden[:, list(full.slots)] = 1
    noise = map_cache(full.cache, lambda x: torch.where(hidden.bool()[:1, None, :, None], x, torch.randn_like(x)))
    masked = recall.read(replace(full, cache=noise, mask=hidden), ids, mask)[0]  # an equivalent mask over a spoiled source
    assert_close(got[mask.bool()], masked[mask.bool()], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(got, recall.read(full, ids, mask)[0], atol=1e-3)


# --------------------------------------------------------------------------------- padding, budgets, rules, gradients


@pytest.mark.parametrize("method", METHODS, ids=name)
def test_padded_batch_matches_single_examples(recall, method):
    todo = episodes()
    if method.arm in ("gist", "rmt"):
        todo[1].events = {}
    batch = collate(todo, MARKERS, PAD)
    got, rows = logits(recall, method, batch, 5), 0
    for episode in todo:
        for query in episode.queries:
            alone = collate([replace(episode, queries=[query])], MARKERS, PAD)
            want = logits(recall, method, alone, 5)[0]
            assert_close(got[rows, : len(want)], want, atol=1e-4, rtol=1e-4)
            rows += 1


@pytest.mark.parametrize("method", [m for m in METHODS if m.slots], ids=name)
def test_one_write_serves_every_budget(recall, method):
    batch = collate([replace(e, events={}) for e in episodes()], MARKERS, PAD)
    ids, mask = batch["suffix"][:2], batch["suffix_mask"][:2]
    together = recall.write(method, **batch["write"], budgets=(1, 2, 4, 6))
    for K, memory in together.items():
        again = recall.write(method, **batch["write"], budgets=(K,))[K]
        assert_close(recall.read(memory, ids, mask)[0], recall.read(again, ids, mask)[0], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("access", ["full", "slot_kv", "state"])
def test_rules_by_hand_and_where_they_agree(recall, access):
    batch = collate(episodes(), MARKERS, PAD)
    alphas = {"coconut": [0] * 5, "residual": [1] * 5, "residual_first": [1, 0, 0, 0, 0], "residual_step_decay": [1, 0.5, 0.25, 0.125, 0.0625]}
    traces = {}
    for arm in CARRY_ARMS:
        traces[arm] = []
        recall.write(Method(arm, access), **batch["write"], budgets=(6,), trace=traces[arm])
        for t, ((s, x, z, new), (later, *_)) in enumerate(zip(traces[arm], traces[arm][1:]), 1):
            assert torch.equal(new, later)
            real = batch["write"]["events"].get(t, (None, torch.zeros(2, 1)))[1].sum(1).long()  # event tokens before x_t, by row
            before = 0 if access == "state" else batch["write"]["document_mask"].sum(1) + t - 1 + (5 * torch.tensor([0, 1]) if t > 3 else 0)
            p = recall.backbone.hf.transformer.wpe(before + real)
            assert_close(x, recall.backbone.final_norm(s))
            assert_close(later, z + alphas[arm][t - 1] * (s - x - p), atol=1e-4, rtol=1e-4)
    first, second, third = ([traces[arm][t][0] for arm in CARRY_ARMS] for t in range(3))
    assert all(torch.equal(s, first[0]) for s in first)
    assert all(torch.equal(s, second[1]) for s in second[1:]) and not torch.allclose(second[0], second[1])
    assert not torch.allclose(third[1], third[2]) and not torch.allclose(third[2], third[3])


def test_identity_ignores_budget_and_equals_the_one_slot_controls(recall):
    batch = collate([replace(e, events={}) for e in episodes()], MARKERS, PAD)
    identity = [logits(recall, Method("identity", "state"), batch, K) for K in (1, 2, 6)]
    assert all(torch.equal(identity[0], other) for other in identity[1:])
    assert torch.equal(identity[0], logits(recall, Method("coconut", "state"), batch, 1))
    assert_close(identity[0], logits(recall, Method("rmt", "vectors"), batch, 1))  # one-vector RMT is the same model


@pytest.mark.parametrize("method", [m for m in METHODS if m.arm != "question_only"], ids=name)
def test_reader_gradients_reach_the_document(recall, method, monkeypatch):
    batch = collate([replace(e, events={}) for e in episodes()], MARKERS, PAD)
    seen, embed = [], recall.backbone.embed

    def keep(ids):
        out = embed(ids)
        if out.requires_grad:
            out.retain_grad()
        seen.append(out)
        return out

    monkeypatch.setattr(recall.backbone, "embed", keep)
    recall(method, batch, 4).backward()
    grads = seen[0].grad.norm(dim=-1)
    assert (grads[batch["write"]["document_mask"].bool()] > 0).all() and (grads[~batch["write"]["document_mask"].bool()] == 0).all()


def test_forced_coefficients_turn_one_rule_into_another(recall):
    batch = collate(episodes(), MARKERS, PAD)
    for access in ("state", "full"):
        same = logits(recall, Method("residual_first", access), batch, 6, alphas={t: 0 for t in (1, 2, 3, 4, 5)})
        assert torch.equal(same, logits(recall, Method("coconut", access), batch, 6))
        once = logits(recall, Method("coconut", access), batch, 6, alphas={1: 1})
        assert torch.equal(once, logits(recall, Method("residual_first", access), batch, 6))


# ------------------------------------------------------------------------------------------------- synthetic tasks


def test_static_conditions_share_everything_but_the_named_change():
    rng = data.stream("static", "val")
    row = {"id": "x", "split": "val"} | data.static_row(rng, POOLS, 4, 2)
    made = {c: static_episode(POOLS, row, c, 4) for c in ("uncued", "cued", "wrong_cue", "uncued_filler", "cued_filler", "twin")}
    plain, target = made["uncued"], row["queries"][0]
    assert target == 2 and sorted(row["queries"]) == [0, 1, 2, 3]
    assert len({len(made[c].document) for c in ("uncued", "cued", "wrong_cue", "twin")}) == 1 and len(plain.document) == 3 + 4 * 4
    assert len(made["uncued_filler"].document) == len(made["cued_filler"].document) == 3 + 4 * 32
    differs = lambda a, b: [i for i, (x, y) in enumerate(zip(a.document, b.document)) if x != y]
    assert differs(plain, made["cued"]) == [1] and made["cued"].document[1] == row["keys"][target] == plain.queries[0].tokens[0]
    assert made["wrong_cue"].document[1] in row["keys"] and made["wrong_cue"].cue != row["keys"][target]
    assert differs(plain, made["twin"]) == [3 + 4 * target + 2]
    assert made["twin"].queries[0].answer == [row["new_value"]] and row["new_value"] not in row["values"]
    assert [q.answer for q in made["twin"].queries[1:]] == [q.answer for q in plain.queries[1:]]
    kept = [t for t in made["uncued_filler"].document[3:] if t in row["keys"] + row["values"]]
    assert kept == [t for pair in zip(row["keys"], row["values"]) for t in pair]


def test_edit_worlds_and_answers_by_hand(recall):
    row = {"id": "x", "split": "val", "load": 4, "keys": [10, 11, 12, 13], "values": [26, 27, 28, 29], "a": 0, "b": 1, "c": 2, "new": 35, "twin": 36}
    made = {w: edit_episode(POOLS, row, w, 3) for w in data.WORLDS}
    assert made["target"].document == [4, 5, 3, 10, 2, 26, 3, 11, 2, 27, 3, 12, 2, 28, 3, 13, 2, 29, 3]
    assert {w: e.events[3] for w, e in made.items()} == {
        "target": [6, 11, 2, 35, 3], "other": [6, 12, 2, 35, 3], "reaffirm": [6, 11, 2, 27, 3], "twin": [6, 11, 2, 35, 3]}
    assert {w: [q.answer[0] for q in e.queries] for w, e in made.items()} == {
        "target": [26, 35], "other": [26, 27], "reaffirm": [26, 27], "twin": [36, 35]}
    assert all([q.tokens for q in e.queries] == [[10, 2], [11, 2]] for e in made.values())  # the question never tells
    for access in ("state", "full"):  # equal traces until the event arrives
        traces = {}
        for world in ("target", "other"):
            traces[world] = []
            recall.write(Method("residual", access), **collate([made[world]], MARKERS, PAD)["write"], budgets=(6,), trace=traces[world])
        same = [torch.equal(a[0], b[0]) for a, b in zip(traces["target"], traces["other"])]
        assert same == [True, True, True, False, False]


SERIES = {"id": "x", "split": "val", "load": 6, "keys": [10, 11, 12, 13, 14, 15], "values": [26, 27, 28, 29, 30, 31], "a": 2, "changed": [5, 0, 4, 1, 3],
          "new": [32, 33, 34, 35, 36], "turns": [4, 1, 5, 2, 3]}  # transition 4 brings the first change, to record 1


def test_series_worlds_and_answers_by_hand():
    several, again = ({n: series_episode(POOLS, SERIES, n, again=a) for n in (0, *CHANGES)} for a in (False, True))
    change = lambda key, value: [6, key, 2, value, 3]
    assert several[0].events == {} and several[1].events == again[1].events == {4: change(11, 35)}
    assert several[3].events == {1: change(15, 32), 4: change(11, 35), 5: change(13, 36)}
    assert several[5].events == {1: change(15, 32), 2: change(10, 33), 3: change(14, 34), 4: change(11, 35), 5: change(13, 36)}
    assert again[3].events == {1: change(13, 32), 4: change(13, 35), 5: change(13, 36)}  # the same turns and values, and the same last event
    for worlds in (several, again):
        assert all(e.document == several[0].document for e in worlds.values())
        assert all([q.tokens for q in e.queries] == [[k, 2] for k in (12, 15, 10, 14, 11, 13)] for e in worlds.values())  # the question never tells
    answers = lambda worlds: {n: [q.answer[0] for q in e.queries] for n, e in worlds.items()}
    assert answers(several) == {0: [28, 31, 26, 30, 27, 29], 1: [28, 31, 26, 30, 35, 29], 2: [28, 32, 26, 30, 35, 29], 3: [28, 32, 26, 30, 35, 36], 5: [28, 32, 33, 34, 35, 36]}
    assert answers(again) == answers(several) | {2: [28, 31, 26, 30, 35, 29], 3: [28, 31, 26, 30, 27, 36], 5: [28, 31, 26, 30, 27, 36]}
    assert [q.role for q in several[2].queries] == ["kept", "changed", "kept", "kept", "changed", "kept"]
    asked = data.series_train_episode(POOLS, SERIES | {"n": 2, "again": False, "asked": [1, 5, 0, 2]}).queries
    assert [(q.tokens[0], q.answer[0]) for q in asked] == [(11, 35), (15, 32), (10, 26), (12, 28)]


def test_more_repeats_switch_documents_and_ask_for_the_fact():
    big = POOLS | {"keys": list(range(100, 4196)), "values": list(range(5000, 5256))}
    rows, _ = data.train_rows("series", big, 1440, set())
    more, cells = data.more_repeats(rows), lambda made: Counter((r["load"], r["n"], r["again"]) for r in made)
    assert set(cells(rows).values()) == {120, 90, 30} and set(cells(more).values()) == {120, 80, 40}  # with several changes, 1 of 4 and then 2 of 3
    assert all({k: v for k, v in a.items() if k not in ("again", "asked")} == {k: v for k, v in b.items() if k not in ("again", "asked")} for a, b in zip(rows, more))
    assert not any(a["again"] and not b["again"] for a, b in zip(rows, more)) and all(a == b for a, b in zip(rows, more) if not b["again"])
    for a, b in zip(rows, more):
        episode = data.series_train_episode(big, b)
        hit = [e[1] for e in episode.events.values()]  # the key of each event
        assert len(b["asked"]) == len(set(b["asked"])) == 4 and len(set(b["asked"]) - set(a["asked"])) <= b["again"]
        if b["again"]:  # the last event of the document gives the answer to one of its questions
            assert len(hit) == b["n"] and set(hit) == {b["keys"][data.repeated(b)]}
            assert [q.answer for q in episode.queries if q.tokens[0] == hit[0]] == [[episode.events[max(episode.events)][3]]]
        else:
            assert len(set(hit)) == b["n"] and data.repeated(b) is None
    documents, questions = data.share_of_repeats(more)
    assert (documents, questions) == (50, 12.5) and data.share_of_repeats(rows)[0] == 18.75 and data.share_of_repeats(rows)[1] < 3


@pytest.mark.parametrize("access", ["state", "full"])
def test_changes_at_different_transitions_share_a_batch(recall, access):
    worlds = [series_episode(POOLS, SERIES, n) for n in (0, *CHANGES)] + [series_episode(POOLS, SERIES, 3, again=True)]
    for method in [Method(arm, access) for arm in ("coconut", "residual", "residual_step_decay")]:
        together = logits(recall, method, collate(worlds, MARKERS, PAD), 6)
        alone = torch.cat([logits(recall, method, collate([w], MARKERS, PAD), 6) for w in worlds])
        assert_close(together, alone, atol=2e-4, rtol=1e-3)
        traces = [[], []]  # with one and with two changes nothing differs before transition 1, where the second one arrives
        for e, trace in zip(worlds[1:3], traces):
            recall.write(method, **collate([e], MARKERS, PAD)["write"], budgets=(6,), trace=trace)
        assert torch.equal(traces[0][0][0], traces[1][0][0]) and not torch.equal(traces[0][1][0], traces[1][1][0])


def test_held_out_documents_never_train_and_cells_are_balanced(monkeypatch):
    monkeypatch.setattr(data, "HELD_OUT", {"val": 6, "test": 12})
    big = POOLS | {"keys": list(range(100, 4196)), "values": list(range(5000, 5256)), "fillers": list(range(6000, 7024))}
    for task, cell, sizes in (("static", ("load", "cued", "filler"), {30}), ("edits", ("load", "t", "world"), {64, 16}), ("series", ("load", "n", "again"), {60, 45, 15})):
        seen = set()
        held = [r for split in ("val", "test") for r in data.held_out_rows(task, big, split, seen)]
        assert len(seen) == len(held) and held[:6] == data.held_out_rows(task, big, "val", set())[:6]
        rows, _ = data.train_rows(task, big, 720, seen)
        assert not {data.signature(r) for r in rows} & {data.signature(r) for r in held}
        assert set(Counter(tuple(r[c] for c in cell) for r in rows).values()) == sizes
    assert set(Counter((r["load"], r["turns"][0]) for r in held if r["split"] == "test").values()) == {2, 3}  # twelve documents, five transitions
    assert all(sorted(r["turns"]) == [1, 2, 3, 4, 5] and len({r["a"], *r["changed"]}) == 6 and not set(r["new"]) & set(r["values"]) for r in held + rows)
    monkeypatch.setattr(data, "LOADS", (1, 2))  # so few possible documents that the draws must collide
    seen = set()
    held = data.held_out_rows("static", POOLS, "test", seen)
    rows, redrawn = data.train_rows("static", POOLS, 400, set(seen))
    assert redrawn > 0 and not {data.signature(r) for r in rows} & {data.signature(r) for r in held}


# ------------------------------------------------------------------------------------------------- the whole cycle


class Words:
    """Stands in for the tokenizer. The synthetic tasks only need its padding id."""

    pad_token_id, eos_token_id = PAD, 1

    def decode(self, ids):
        return " ".join(map(str, ids))


CONFIG = """
model: tiny
tuning: full
precision: fp32
task: {task}
seeds: [17]
epochs: 2
batch_size: 16
micro_batch: 6
lr: 1.0e-3
warmup_frac: 0.05
weight_decay: 0.01
grad_clip: 1.0
step_decay_gamma: 0.5
budgets: {budgets}
extrapolated: {extrapolated}
primary_budget: 6
primary_loads: {loads}
primary_step: 3
eval_batch: 5
slot_input: norm
visible_slots: all
arms:
  state: [residual]
"""


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Tiny data, a tiny model behind the real loaders, and a function that runs one of the programs."""
    monkeypatch.setattr(data, "LOADS", (1, 2, 4))
    monkeypatch.setattr(data, "EDIT_LOADS", (4,))
    monkeypatch.setattr(data, "SERIES_LOADS", (6,))
    monkeypatch.setattr(data, "HELD_OUT", {"val": 7, "test": 8})
    monkeypatch.setattr(data, "FOLDER", tmp_path / "records")
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runs, "describe", lambda cfg, model: {"config": cfg, "device": "cpu", "commit": "0123456789"})

    def fresh(cfg, arm, seed):
        torch.manual_seed(0)
        size = GPT2Config(vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_positions=128, initializer_range=0.2,
                          resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
        return LatentReasoner(GPT2Backbone(GPT2LMHeadModel(size).float(), list(MARKERS))), Words()

    monkeypatch.setattr(runs, "build_model", fresh)
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "pools.json").write_text(json.dumps(POOLS))
    for task in data.TASKS:
        data.prepare(task, POOLS, Words(), n_train=90)

    def run(module, config, access=None, arm=None, *more):
        cell = ["--access", access, "--arm", arm] if arm else []
        monkeypatch.setattr(sys, "argv", ["program", "--config", str(config), *cell, "--seed", "17", *more])
        module.main()

    def config(name, task, budgets="[1, 2, 4, 6]", extrapolated="[12]", loads="[2, 4]"):
        path = tmp_path / f"recall_{name}.yaml"
        path.write_text(CONFIG.format(task=task, budgets=budgets, extrapolated=extrapolated, loads=loads))
        return path

    return run, config


def test_train_resume_reload_and_score(small, monkeypatch, capsys):
    run, config = small
    broken, straight = config("broken", "static"), config("straight", "static")
    order = train.epoch_order

    def interrupt(n, seed, stage, epoch):
        if epoch == 1:
            raise KeyboardInterrupt
        return order(n, seed, stage, epoch)

    monkeypatch.setattr(train, "epoch_order", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(train, broken, "state", "residual")
    with pytest.raises(SystemExit, match="not finished"):
        run(evaluate, broken, "state", "residual", "--split", "val")
    monkeypatch.setattr(train, "epoch_order", order)
    run(train, broken, "state", "residual")
    assert "resuming after epoch 1" in capsys.readouterr().out
    run(train, straight, "state", "residual")
    folders = [runs.folder(runs.load(c), "state", "residual", 17) for c in (broken, straight)]
    weights = [torch.load(f / "best.pt", weights_only=True) for f in folders]
    assert weights[0].keys() == weights[1].keys() and all(torch.equal(weights[0][n], weights[1][n]) for n in weights[0])
    assert not (folders[0] / "resume.pt").exists() and folders[0].parts[-4:] == ("broken", "state", "residual", "seed17")

    # Settings are part of a run. Another access condition has its own folder, so nothing can be reused there.
    text = straight.read_text()
    straight.write_text(text.replace("step_decay_gamma: 0.5", "step_decay_gamma: 0.25"))
    for module, more in ((train, ()), (evaluate, ("--split", "val"))):
        with pytest.raises(SystemExit, match="step_decay_gamma"):
            run(module, straight, "state", "residual", *more)
    straight.write_text(text)
    with pytest.raises(SystemExit, match="not finished"):
        run(evaluate, straight, "slot_kv", "residual", "--split", "val")

    run(evaluate, straight, "state", "residual", "--split", "val")
    got, rows = np.load(folders[1] / "eval" / "val.npz"), data.load_rows("static", "val")
    chosen = json.loads((folders[1] / "selection.json").read_text())["selected"]
    gold = np.array([r["values"][r["queries"][0]] for r in rows])
    right, loads = got["uncued.pred"][:, 0, 3] == gold, np.array([r["load"] for r in rows])
    assert got["uncued.budgets"].tolist() == [1, 2, 4, 6, 12] and got["uncued.pred"].shape == (21, 4, 5)
    assert chosen["score"] == pytest.approx(np.mean([right[loads == n].mean() for n in (2, 4)]))  # the saved file is the chosen epoch
    assert (got["uncued.pred"][loads == 1][:, 1:] == -1).all() and (got["uncued.pred"][loads == 4] >= 0).all()
    same = got["uncued.nll"][:, 0, :4]
    assert np.allclose(got["run_as_residual_first.nll"][:, 0, :2], same[:, :2]) and not np.allclose(got["run_as_coconut.nll"][:, 0, 1:], same[:, 1:])
    assert np.allclose(got["run_as_coconut.nll"][:, 0, 0], same[:, 0])
    assert np.allclose(got["shared.nll"][:, 0, 0], same[:, 0]) and not np.allclose(got["shared.nll"][:, 0, 1:], same[:, 1:])
    moved = got["motion"]  # twelve slots, eleven transitions, and x_12 is never fed to a transition
    assert moved.shape == (21, 12, 6) and np.isfinite(moved[..., [0, 3, 5]]).all() and np.isfinite(moved[:, :-1, [1, 4]]).all() and np.isfinite(moved[:, :-2, 2]).all()
    assert np.isnan(moved[:, -1, [1, 2, 4]]).all() and np.isnan(moved[:, -2, 2]).all()


def test_the_state_for_resuming_can_live_on_another_disk(small, monkeypatch, tmp_path, capsys):
    run, config = small
    path, order = config("scratch", "edits", "[6]", "[]", "[4]"), train.epoch_order
    out, scratch = runs.folder(runs.load(path), "state", "residual", 17), tmp_path / "scratch"
    there = scratch / "recall" / "scratch" / "state" / "residual" / "seed17" / "resume.pt"

    def interrupt(n, seed, stage, epoch):
        if epoch == 1:
            raise KeyboardInterrupt
        return order(n, seed, stage, epoch)

    for place in (None, scratch):  # an old state in the run's own folder is still found after the setting has changed
        monkeypatch.setenv("RC_SCRATCH", str(scratch)) if place else monkeypatch.delenv("RC_SCRATCH", raising=False)
        monkeypatch.setattr(train, "epoch_order", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(train, path, "state", "residual")
        assert (out / "resume.pt").exists() and not there.exists()
    (out / "resume.pt").unlink()
    with pytest.raises(KeyboardInterrupt):
        run(train, path, "state", "residual")
    assert there.exists() and not (out / "resume.pt").exists() and (out / "best.pt").exists()
    monkeypatch.setattr(train, "epoch_order", order)
    capsys.readouterr()
    run(train, path, "state", "residual")
    assert "resuming after epoch 1" in capsys.readouterr().out and (out / "selection.json").exists()
    assert not there.exists() and not (out / "resume.pt").exists() and not list(tmp_path.rglob("*.tmp"))


def test_a_longer_run_repeats_the_shorter_one_and_keeps_its_last_state(small, monkeypatch, tmp_path):
    """The learning rate is constant after a warm-up of the same number of updates. On a GPU this holds up to rounding, see the design of the online study."""
    run, config = small
    short, long = (config(name, "edits", "[6]", "[]", "[4]") for name in ("short", "long"))
    long.write_text(long.read_text().replace("epochs: 2", "epochs: 4").replace("warmup_frac: 0.05", "warmup_frac: 0.025") + "keep_state: true\n")
    monkeypatch.setenv("RC_SCRATCH", str(tmp_path / "scratch"))
    for path in (short, long):
        run(train, path, "state", "residual")
    done = [json.loads((runs.folder(runs.load(path), "state", "residual", 17) / "selection.json").read_text()) for path in (short, long)]
    assert done[1]["epochs"][:2] == done[0]["epochs"] and len(done[1]["epochs"]) == 4 and done[1]["updates"] == 2 * done[0]["updates"]
    kept = [p for p in tmp_path.rglob("resume.*")]
    assert kept == [tmp_path / "scratch" / "recall" / "long" / "state" / "residual" / "seed17" / "resume.pt"]
    state = torch.load(kept[0], weights_only=True)
    assert json.loads(json.dumps(state["progress"]["epochs"])) == done[1]["epochs"] and state["scheduler"]["last_epoch"] == done[1]["updates"]


@pytest.mark.parametrize("access, arm", [("slot_kv", "gist"), ("vectors", "rmt"), ("full", "coconut"), ("full", "question_only"), ("state", "identity"),
                                         ("state", "online_rmt"), ("state", "gated_blend")])
def test_every_kind_of_memory_trains_and_scores(small, access, arm):
    run, config = small
    path = config("kinds", "static")
    run(train, path, access, arm)
    run(evaluate, path, access, arm, "--split", "test")
    got = np.load(runs.folder(runs.load(path), access, arm, 17) / "eval" / "test.npz")
    assert ("slots_only.pred" in got) == (access == "full" and arm == "coconut") and ("swapped.pred" in got) == (arm != "question_only")
    assert got["cued.pred"].shape == (24, 1, 1 if arm in ("question_only", "identity") else 4)
    if arm == "question_only":  # nothing about the document reaches the reader
        assert np.array_equal(got["cued.nll"], got["uncued.nll"][:, :1]) and np.array_equal(got["cued.nll"], got["wrong_cue.nll"])

    # Cost at six slots. One cache column is 2 layers x keys and values x 32 numbers, one vector is 32 numbers, FP32 is 4 bytes.
    cost = cost_of(run, path, access, arm)
    document = static_episode(POOLS, next(r for r in data.load_rows("static", "val") if r["load"] == 4), "uncued", 4).document
    numbers = {"gist": 6 * 128, "rmt": 6 * 32, "coconut": (len(document) + 1 + 6) * 128, "question_only": 0}.get(arm, 32)
    assert (cost["document_tokens"], cost["memory_elements"], cost["memory_bytes"]) == (len(document) + 1, numbers, 4 * numbers)
    assert (cost["write_passes"], cost["read_passes"]) == ({"gist": 1 + 6, "rmt": 1 + 1, "coconut": 1 + 6, "question_only": 0, "identity": 1}.get(arm, 1 + 5), 1)
    assert cost["dtype"] == (None if arm == "question_only" else "float32") and cost["documents"] == 7 - 5


def cost_of(run, path, access, arm):
    run(evaluate, path, access, arm, "--split", "cost")
    return json.loads((runs.folder(runs.load(path), access, arm, 17) / "eval" / "cost.json").read_text())


@pytest.mark.parametrize("access, arm", [("state", "coconut"), ("full", "residual"), ("slot_kv", "residual_step_decay"), ("full", "direct"), ("state", "identity")])
def test_edit_runs_and_the_forced_coefficient(small, access, arm):
    run, config = small
    path = config("edits", "edits", "[6]", "[]", "[4]")
    run(train, path, access, arm)
    run(evaluate, path, access, arm, "--split", "val")
    got = np.load(runs.folder(runs.load(path), access, arm, 17) / "eval" / "val.npz")
    assert got["worlds.pred"].shape == (7, 4, 3, 2) and got["no_event.nll"].shape == (7, 2)
    target = got["worlds.nll"][:, 0, 1]  # world "target", transition 3
    if arm in CARRY_ARMS:
        same = {"coconut": "alpha0", "residual": "alpha1"}.get(arm)
        close = {a: np.allclose(got[f"{a}.nll"], target, atol=1e-4) for a in ("alpha0", "alpha1")}
        assert close == {"alpha0": same == "alpha0", "alpha1": same == "alpha1"}
    assert ("shared_event.pred" in got) == ("shared_rest.pred" in got) == (access == "state" and arm in CARRY_ARMS)
    if arm in CARRY_ARMS:  # a carry of one at the quiet steps changes every rule but R
        assert np.allclose(got["carry_rest.nll"], target, atol=1e-4) == (arm == "residual")
    if arm == "identity":  # it cannot take in an event
        assert np.allclose(got["worlds.nll"][:, 0, :, 0], got["no_event.nll"][:, None, 0], atol=1e-5)
    # Passes: the document, then five transitions with the event inside one of them, or six slots and the event in the growing cache.
    assert cost_of(run, path, access, arm)["write_passes"] == {"identity": 1, "direct": 1 + 1}.get(arm, 1 + 5 if access == "state" else 1 + 6 + 1)


@pytest.mark.parametrize("access, arm", [("state", "residual"), ("state", "residual_step_decay"), ("full", "direct")])
def test_series_runs(small, access, arm):
    run, config = small
    path = config("series", "series", "[6]", "[]", "[6]")
    run(train, path, access, arm)
    run(evaluate, path, access, arm, "--split", "val")
    out = runs.folder(runs.load(path), access, arm, 17)
    got, rows = np.load(out / "eval" / "val.npz"), data.load_rows("series", "val")
    assert got["several.pred"].shape == (7, 5, 6) and got["again.nll"].shape == (7, 3, 6)
    # The score of the chosen epoch, again from the saved answers: fact a and the first change, over 1, 2, 3 and 5 changes.
    right = [[p[0] == r["values"][r["a"]] and p[r["turns"][0]] == r["new"][r["turns"][0] - 1] for p in worlds[1:]] for r, worlds in zip(rows, got["several.pred"])]
    chosen = json.loads((out / "selection.json").read_text())["selected"]
    assert chosen["score"] == pytest.approx(np.mean(right)) and [chosen["by_changes"][str(n)] for n in CHANGES] == pytest.approx(np.mean(right, 0), abs=1e-4)
    last = [[p[2][0] == r["values"][r["a"]] and p[2][5] == r["new"][4], p[2][5] == r["new"][4]] for r, p in zip(rows, got["again.pred"])]  # five changes to one fact
    assert chosen["again"] == pytest.approx(np.mean(last, 0), abs=1e-4)
    state = access == "state"
    assert ("shared_5.pred" in got) == ("motion_one" in got) == ("run_as_coconut.pred" in got) == state and ("run_as_residual.pred" in got) == (arm == "residual_step_decay")
    if state:
        assert got["shared_3.pred"].shape == (7, 1, 6) and got["motion"].shape == got["motion_one"].shape == (7, 6, 6)
        assert not np.allclose(got["run_as_coconut.nll"], got["several.nll"])
    assert cost_of(run, path, access, arm)["write_passes"] == (1 + 5)


def test_twins_differ_in_the_previous_value_only():
    row = SERIES | {"values": list(SERIES["values"]), "new": list(SERIES["new"])}
    made = removal.twins(POOLS, row, 40)  # all changes hit record 3 with the key 13, whose value is 29 in the document and 35 right before the last one
    (one, one_twin, first), (five, five_twin, fourth) = (made[w] for w in removal.WORLDS)
    assert (first, fourth) == (29, 35) and row == SERIES and set(one.events) == {5} and set(five.events) == {1, 2, 3, 4, 5}
    assert [(a, b) for a, b in zip(one.document, one_twin.document) if a != b] == [(29, 40)] and one.events == one_twin.events == {5: [6, 13, 2, 36, 3]}
    assert five.document == five_twin.document == one.document and {t for t in five.events if five.events[t] != five_twin.events[t]} == {4}
    assert five.events[4] == [6, 13, 2, 35, 3] and five_twin.events[4] == [6, 13, 2, 40, 3] and five.events[5] == one.events[5]
    assert all([(q.tokens, q.answer) for q in e.queries] == [([13, 2], [36])] for e in (one, one_twin, five, five_twin))


def test_the_update_of_a_twin_removes_only_what_it_knows():
    """States with one number per value. Value 1 is replaced by value 2, and the twin had value 3 instead of 1."""
    real, twin, new = (torch.eye(4)[i][None] for i in (1, 3, 2))
    for removes, expected in ((True, [0, 1, 1, -1]), (False, [0, 1, 1, 0])):
        step = lambda s, t, rule, event, removes=removes: (s + event - removes * s, None)
        model, rule = SimpleNamespace(strict_step=step), RULES["residual"]
        assert removal.next_state(model, rule, real, real, 5, new)[0].tolist() == ([0, 0, 1, 0] if removes else [0, 1, 1, 0])
        assert removal.next_state(model, rule, real, twin, 5, new)[0].tolist() == expected  # value 1 is back, or it was there all the time


@pytest.mark.parametrize("arm", ["coconut", "residual", "residual_step_decay"])
def test_removal_starts_from_the_saved_answers(small, arm):
    run, config = small
    path = config("series", "series", "[6]", "[]", "[6]")
    path.write_text(path.read_text().replace("state: [residual]", f"state: [{arm}]"))
    run(train, path, "state", arm)
    run(evaluate, path, "state", arm, "--split", "val")
    out = runs.folder(runs.load(path), "state", arm, 17) / "eval"
    run(removal, path, None, None, "--arm", arm, "--split", "val")
    found, saved, rows = np.load(out / "removal_val.npz"), np.load(out / "val.npz"), data.load_rows("series", "val")
    assert np.array_equal(found["pred"][:, 1, 0], saved["again.pred"][:, 2, 5]) and found["pred"].shape == (7, 2, 2) and (found["pred"] >= 0).all()
    assert found["last"].tolist() == [r["new"][4] for r in rows]
    assert found["previous"].tolist() == [[r["values"][r["changed"][4]], r["new"][3]] for r in rows]
    assert not any(t in r["values"] + r["new"] for t, r in zip(found["twin"], rows))
    assert ("scaled" in found) == ("sizes" in found) == (arm == "residual")
    if arm == "residual":  # the sum of all updates is the trained model, and a larger one is not
        assert found["scaled"].shape == (7, 4, 2) and np.array_equal(found["scaled"][:, 0, 0], found["pred"][:, 1, 0]) and (found["scaled"] >= 0).all()
        assert np.array_equal(found["scaled"][:, 0, 1], saved["again.pred"][:, 2, 0])  # the untouched fact
        assert found["sizes"].shape == (7, 5) and (found["sizes"] > 0).all()


def test_scaled_updates_add_up():
    states = [torch.tensor([[float(x), 1.0]]) for x in (1, 2, 4, 7, 11, 16)]
    updates = removal.updates_of(states)
    assert [u.tolist() for u in updates] == [[[x, 0.0]] for x in (1.0, 2.0, 3.0, 4.0, 5.0)]
    final = {name: (states[0] + sum(w * u for w, u in zip(weights, updates))).tolist()[0] for name, weights in removal.SCALED.items()}
    assert final == {"as trained": [16, 1], "last update × 1.45": [pytest.approx(18.25), 1], "last update × 0.69": [pytest.approx(14.45), 1], "third update × 2": [19, 1]}


def test_series_again_trains_on_its_own_file(small, monkeypatch):
    run, config = small
    path, read = config("series_again", "series", "[6]", "[]", "[6]"), []
    path.write_text(path.read_text() + "train_split: train_again\n")
    load_rows = evaluate.load_rows
    monkeypatch.setattr(evaluate, "load_rows", lambda *args: read.append(args[:2]) or load_rows(*args))
    run(train, path, "state", "residual")
    assert read[0] == ("series", "train_again") and set(read[1:]) == {("series", "val")}
    episodes = evaluate.training_episodes(runs.load(path), Words())
    assert Counter(e.meta["again"] for e in episodes)[True] > 90 / 3 and [e.group_id for e in episodes] == [r["id"] for r in data.load_rows("series", "train")]
    folder = runs.folder(runs.load(path), "state", "residual", 17)
    assert folder.parts[-4] == "series_again" and json.loads((folder / "run.json").read_text())["settings"]["train_split"] == "train_again"
    path.write_text(path.read_text().replace("train_split: train_again\n", ""))
    with pytest.raises(SystemExit, match="train_split"):
        run(evaluate, path, "state", "residual", "--split", "val")


START = """start: {{lr: 1.0e-3, batch_size: 4, updates: {updates}, loads: [2, 4], keys: 4, next_below: {below}, validate_every: 40}}
"""


def test_shared_start_grows_and_every_arm_continues_from_it(small, capsys):
    run, config = small
    path = config("started", "static")
    text = path.read_text()
    path.write_text(text + START.format(updates=80, below=1000))
    with pytest.raises(SystemExit, match="recall.warmup"):
        run(train, path, "state", "residual")
    run(warmup, path)
    lines = [json.loads(line) for line in (runs.start_folder(17) / "log.jsonl").read_text().splitlines()]
    assert [(r["keys"], r["loads"]) for r in lines if "recall_by_load" not in r] == [(16, [2, 4])]  # 10 batches a level: 4, 8, 16 keys, then load 4
    assert [r["update"] for r in lines if "recall_by_load" in r] == [40, 80] and set(lines[-1]["recall_by_load"]) == {"1", "2", "4"}
    run(warmup, path)
    assert "is trained" in capsys.readouterr().out
    carry = json.loads((runs.start_folder(17) / "carry.json").read_text())
    assert set(carry) == set(CARRY_ARMS) and all(set(by_slots) == {"1", "2", "4", "6"} for by_slots in carry.values())
    assert all(carry[arm]["1"] == lines[-1]["recall_by_load"] for arm in CARRY_ARMS) and carry["residual"]["2"] == carry["residual_first"]["2"]

    started = torch.load(runs.start_folder(17) / "start.pt", weights_only=True)
    cfg, seen = runs.load(path), {}
    for arm, access in (("residual", "state"), ("rmt", "vectors")):
        model, _ = runs.build(cfg, runs.method_of(cfg, access, arm), 17)
        assert not all(torch.equal(p, started[n]) for n, p in model.named_parameters() if n in started)
        seen[arm] = runs.load_start(cfg, model, 17, arm)
        assert all(torch.equal(p, started[n]) for n, p in model.named_parameters() if n in started)
    assert len(set(seen.values())) == 1
    run(train, path, "state", "residual")
    assert json.loads((runs.folder(cfg, "state", "residual", 17) / "run.json").read_text())["start_sha256"] == seen["residual"]

    # Another warm-up may not be reused, and a run knows what it started from.
    path.write_text(text + START.format(updates=80, below=0.5))
    for module, cell in ((train, ("state", "coconut")), (warmup, ())):
        with pytest.raises(SystemExit, match="next_below"):
            run(module, path, *cell)
    path.write_text(text)
    with pytest.raises(SystemExit, match="start"):
        run(train, path, "state", "residual")


def test_own_start_follows_the_rule_and_the_budgets_of_its_arm(small, monkeypatch):
    run, config = small
    path = config("own", "static")
    text = path.read_text() + START.format(updates=80, below=1000)
    path.write_text(text)
    with pytest.raises(SystemExit):  # the shared start belongs to no arm
        run(warmup, path, None, None, "--arm", "residual")
    path.write_text(text.replace("start: {", "start: {own: true, "))
    with pytest.raises(SystemExit):  # an own one needs its arm
        run(warmup, path)
    with pytest.raises(SystemExit, match="--arm residual"):
        run(train, path, "state", "residual")

    used, forward = set(), RecallModel.forward
    monkeypatch.setattr(RecallModel, "forward", lambda self, method, batch, K: used.add((method, K)) or forward(self, method, batch, K))
    cfg, weights = runs.load(path), {}
    for arm in ("coconut", "residual"):
        used.clear()
        run(warmup, path, None, None, "--arm", arm)
        assert used == {(Method(arm, "state"), K) for K in (1, 2, 4, 6)}
        folder = runs.start_folder(17, arm)
        last = json.loads((folder / "log.jsonl").read_text().splitlines()[-1])["recall_by_load"]
        assert last == json.loads((folder / "carry.json").read_text())[arm] and set(last) == {"1", "2", "4", "6"}
        weights[arm] = torch.load(folder / "start.pt", weights_only=True)
        model, _ = runs.build(cfg, runs.method_of(cfg, "state", arm), 17)
        runs.load_start(cfg, model, 17, arm)
        assert all(torch.equal(p, weights[arm][n]) for n, p in model.named_parameters() if n in weights[arm])
    assert any(not torch.equal(weights["coconut"][n], p) for n, p in weights["residual"].items()) and not runs.start_folder(17).exists()
    run(train, path, "state", "residual")
    path.write_text(path.read_text().replace("budgets: [1, 2, 4, 6]", "budgets: [1, 6]"))
    with pytest.raises(SystemExit, match="budgets"):
        run(warmup, path, None, None, "--arm", "coconut")


def test_warm_up_documents_by_hand():
    rng, keys, values = np.random.default_rng(0), np.array(POOLS["keys"]), np.array(POOLS["values"])
    for _ in range(20):
        e = warmup.draw(rng, POOLS, keys[:4], values, 4, queries=3)
        pairs = {e.document[i]: e.document[i + 2] for i in range(3, len(e.document), 4)}
        assert e.document[:3] == [4, 5, 3] and set(pairs) == {10, 11, 12, 13} and len(set(pairs.values())) == 4
        assert len(e.queries) == 3 and all(q.answer == [pairs[q.tokens[0]]] and q.tokens[1] == 2 for q in e.queries)


def test_micro_batches_respect_both_limits():
    chunk = [Episode(str(i), "", "", "", [0] * n, []) for i, n in enumerate((2, 3, 3, 4, 10, 30))]
    sizes = lambda **cfg: [len(part) for part in train.micro_batches(chunk, cfg)]
    assert sizes(micro_batch=4) == [4, 2] == sizes(micro_batch=4, micro_tokens=None)
    assert sizes(micro_batch=4, micro_tokens=12) == [3, 1, 1, 1]  # 3 x 3 fits, 4 x 4 does not, and a long document goes alone
    assert sizes(micro_batch=2, micro_tokens=1000) == [2, 2, 2]


@pytest.mark.parametrize("arm, alphas", [("coconut", [0] * 5), ("residual", [1] * 5), ("residual_first", [1, 0, 0, 0, 0]), ("residual_step_decay", [1, 0.5, 0.25, 0.125, 0.0625])])
def test_mean_updates_leave_only_the_carry(recall, arm, alphas):
    """If all documents get the mean update, the difference between two of them is multiplied by alpha at every transition and nothing else happens to it."""
    method, s1 = Method(arm, "state"), 3 * torch.randn(3, 32, generator=torch.Generator().manual_seed(5))
    own = recall.strict_states(s1, method, {}, 6)
    states = recall.strict_states(s1, method, {}, 6, shared=range(1, 6))
    gap = s1[0] - s1[2]
    for s, alpha in zip(states[1:], alphas):
        gap = alpha * gap
        assert_close(s[0] - s[2], gap, atol=2e-4, rtol=1e-4)
    assert_close(states[1].mean(0), own[1].mean(0), atol=1e-4, rtol=1e-4)
    late = recall.strict_states(s1, method, {}, 6, shared=(4,))
    assert all(torch.equal(a, b) for a, b in zip(late[:4], own[:4])) and not torch.allclose(late[4], own[4])
    with pytest.raises(AssertionError):
        recall.write(Method(arm, "full"), **collate(episodes(), MARKERS, PAD)["write"], shared=(1,))


@pytest.mark.parametrize("arm", ["coconut", "residual", "residual_step_decay"])
def test_parts_add_up_to_the_next_state(recall, arm):
    method, (s, _) = Method(arm, "state"), torch.randn(2, 5, recall.backbone.hf.config.n_embd)
    states = recall.strict_states(s, method, {}, 6, trace=(trace := []))
    for t, (before, x, z, after) in enumerate(trace, 1):
        passed, update = parts.split_step(recall, method.rule, before, t)
        alpha, p = {"coconut": 0, "residual": 1, "residual_step_decay": 0.5 ** (t - 1)}[arm], recall.backbone.hf.transformer.wpe.weight[0]
        assert_close(passed, alpha * before + (1 - alpha) * (x + p))
        assert_close(update, z - x - p, rtol=1e-4, atol=1e-5)
        assert_close(passed + update, states[t], rtol=1e-4, atol=1e-5)


def test_parts_match_the_saved_answers(small, tmp_path):
    run, config = small
    path = config("parts", "static")
    for arm in ("coconut", "residual"):
        run(train, path, "state", arm)
        run(evaluate, path, "state", arm, "--split", "val")
    run(parts, path, None, None, "--split", "val")
    rows = {(r["arm"], r["averaged over documents"]): r for r in read_csv(runs.report_dir(runs.load(path), "val") / "parts.csv")}
    assert len(rows) == 6  # the third rule was not trained
    held_out = data.load_rows("static", "val")
    gold, loads = np.array([r["values"][r["queries"][0]] for r in held_out]), np.array([r["load"] for r in held_out])
    for arm, short in (("coconut", "C"), ("residual", "R")):
        saved = np.load(runs.folder(runs.load(path), "state", arm, 17) / "eval" / "val.npz")
        for name, averaged in (("uncued", "nothing"), ("shared", "the update")):  # for R both programs replace the same update
            if short == "R" or name == "uncued":
                for b, K in enumerate((1, 2, 4, 6)):
                    right = saved[f"{name}.pred"][:, 0, b] == gold
                    assert float(rows[short, averaged][f"K={K}"]) == pytest.approx(100 * np.mean([right[loads == n].mean() for n in (2, 4)]), abs=1e-3)
    sizes = read_csv(runs.report_dir(runs.load(path), "val") / "part_sizes.csv")
    assert [(r["arm"], r["after slot"]) for r in sizes] == [(a, str(t)) for a in "CR" for t in range(1, 6)]


def test_motion_by_hand():
    """Two documents. The mean of s_1 is (2, 0), so the document parts are (1, 0) and (-1, 0). The update adds (5, 2) and (5, -2)."""
    s, new = torch.tensor([[3.0, 0], [1, 0]]), torch.tensor([[8.0, 2], [6, -2]])
    x, z = torch.tensor([[1.0, 0], [0, 2]]), torch.tensor([[1.0, 4], [0, 6]])
    r = evaluate.motion([([1, 0], [(s, x, z, new)])], 2, Method("residual", "state").rule)
    nan = np.nan
    assert np.allclose(r[1], [[3 / 2**0.5, 8**0.5, nan, 0.5**0.5, 2**0.5, 1], [34**0.5, nan, nan, 2.5**0.5, nan, 5**-0.5]], equal_nan=True)  # row 1 is the first document
    c = evaluate.motion([([0, 1], [(s, x, z, new)])], 2, Method("coconut", "state").rule)
    assert np.allclose(c[0, 0, 4], 2.5**0.5) and np.allclose(np.delete(c[0], 4, 1), np.delete(r[1], 4, 1), equal_nan=True)  # the update of C is the next state


def test_transplanted_first_state_reproduces_the_donor(recall):
    """State access: s_1 is all that later transitions know of the document, so the twin's s_1 gives the twin's logits."""
    row = {"id": "x", "split": "val"} | data.static_row(data.stream("static", "val"), POOLS, 4, 1)
    original, twin = (collate([static_episode(POOLS, row, c, 2)], MARKERS, PAD) for c in ("uncued", "twin"))
    for arm in ACCESS["state"]:
        method = Method(arm, "state")
        donor = recall.core.start(twin["write"]["document"], twin["write"]["document_mask"]).s
        moved = recall.vector_memory(recall.strict_states(donor, method, {}, 6)[-1], method)
        read = lambda memory: recall.backbone.lm_head(recall.read(memory.take(original["owner"]), original["suffix"], original["suffix_mask"])[0][:, 2])
        assert torch.equal(read(moved), read(recall.write(method, **twin["write"], budgets=(6,))[6]))
        assert not torch.allclose(read(moved), read(recall.write(method, **original["write"], budgets=(6,))[6]))


# --------------------------------------------------------------------------------------------------- natural text


def test_squad_scoring_and_sentences():
    assert text.normalize("The  U.S. (a Country)!") == "us country"
    assert text.exact("The Eiffel-Tower.", ["a tower", "eiffeltower"]) == 1 and text.exact("Paris, France", ["Paris"]) == 0
    assert text.f1("in Paris France", ["Paris"]) == pytest.approx(0.5) and text.f1("Rome", ["Paris", "rome "]) == 1 and text.f1("", ["x"]) == 0
    passage = 'Dr. J. K. Smith (d. 1153) left the U.S. in 1860.[2] "It was cold." He said so! In 1870 he came back.'
    parts = [passage[a:b] for a, b in text.sentences(passage)]
    assert parts == ["Dr. J. K. Smith (d. 1153) left the U.S. in 1860.[2]", '"It was cold."', "He said so!", "In 1870 he came back."]
    assert text.sentences("") == [] and text.sentences(" One.") != []


def squad_article(title, n):
    """Paragraphs in which the answer word also occurs before the annotated span."""
    paragraphs = []
    for i in range(n):
        context = f"Red {title}{i} stood in the north for years. The colour of {title}{i} was red for years. Nobody in {title}{i} ever knew the reason why."
        start = context.index("red for")
        qas = [{"id": f"{title}{i}", "question": f"What colour was {title}{i}?", "answers": [{"text": "red", "answer_start": start}]},
               {"id": f"{title}{i}x", "question": "What spans two?", "answers": [{"text": "years. The", "answer_start": context.index("years. The")}]}]
        paragraphs.append({"context": context, "qas": qas})
    return {"title": title, "paragraphs": paragraphs}


class Letters:
    """One token per character, enough to follow the text through the adapters."""

    pad_token_id = eos_token_id = 0

    def __call__(self, string):
        return {"input_ids": [min(ord(c), 255) for c in string]}

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_text_adapters_keep_articles_apart_and_evidence_right(tmp_path):
    path = tmp_path / "squad.json"
    path.write_text(json.dumps({"data": [squad_article(t, 6) for t in ("Alo", "Bem", "Cid", "Dov", "Eri", "Fug", "Gat", "Hul", "Ist", "Jup")]}))
    questions = text.read_squad(path)
    group = text.article_groups(q["article"] for q in questions)
    assert Counter(group.values()) == {"train": 8, "val": 1, "pairs": 1}
    mine = [q for q in questions if group[q["article"]] == "train"]
    rows, dropped = text.rows_of("short_squad", mine, "train", Letters(), 0)
    assert dropped == {"answer crosses a sentence boundary": 48} and len(rows) == 48
    assert all(r["document"].startswith("The colour of") for r in rows)  # the annotated sentence, not the first match of "red"
    rows, _ = text.rows_of("short_squad_d2", mine, "train", Letters(), 0)
    assert Counter(r["place"] for r in rows) == {0: 16, 1: 16, 2: 16}
    for r in rows:
        parts = [r["document"][a:b] for a, b in text.sentences(r["document"])]
        assert len(parts) == 3 and parts[r["place"]] == f"The colour of {r['id']} was red for years."
        assert not any(text.contains(p, r["answers"]) for i, p in enumerate(parts) if i != r["place"])

    # Pairs only come from their own articles, and only if the swapped entity is the whole answer.
    side = [q for q in questions if group[q["article"]] == "pairs"]
    swap = lambda q, old="red", new="teal", **more: {
        "id": q["id"], "question": q["question"], "original_context": q["context"], "modified_context": q["context"].replace(old, new),
        "original_answer": "red", "faithful_answer": new, "original_entity": old, "replacement_entity": new, "entity_type": "X"} | more
    swaps = [swap(mine[0]), swap(side[0]), swap(side[2], old="was red", new="was teal"), swap(side[4], modified_context="Something else."),
             swap(side[6], original_context="Something else.")]
    pairs, dropped = text.pair_rows("short_squad", side, swaps, Letters())
    assert [p["id"] for p in pairs] == [side[0]["id"]] and not {p["article"] for p in pairs} & {r["article"] for r in rows}
    assert pairs[0]["original"] == {"document": f"The colour of {side[0]['id']} was red for years.", "answer": "red"}
    assert pairs[0]["edited"] == {"document": f"The colour of {side[0]['id']} was teal for years.", "answer": "teal"}
    assert dropped == {"answer is more than the replaced entity": 1, "edited text is not a plain replacement": 1, "does not match its SQuAD question": 1}


def test_text_is_written_once_and_answered_from_the_query(recall):
    """Several questions about one document get the answers that they get alone, and no gold token is an input at generation."""
    class Few(Letters):  # letters folded into the tiny vocabulary
        pad_token_id, eos_token_id = PAD, 1
        __call__ = lambda self, string: {"input_ids": [ord(c) % 57 + 2 for c in string]}

    tok, cfg = Few(), {"eval_batch": 4, "eval_columns": 500, "precision": "fp32"}
    make = lambda i, doc, q, a: {"id": i, "article": "A", "split": "val", "document": doc, "question": q, "answer": a, "answers": [a]}
    rows = [make("1", "One two.", "who", "xy"), make("2", "A much longer text.", "what is", "z"), make("3", "One two.", "whose", "uvw")]
    for access, arm in (("state", "residual"), ("full", "coconut"), ("slot_kv", "gist"), ("full", "direct")):
        method, budgets = Method(arm, access), [2, 6]
        together = evaluate.answer(recall, tok, method, rows, cfg, budgets)
        alone = [evaluate.answer(recall, tok, method, [r], cfg, budgets)[0] for r in rows]
        assert [t["text"] for t in together] == [a["text"] for a in alone]
        assert np.allclose([t["nll"] for t in together], [a["nll"] for a in alone], atol=2e-3)
        other = evaluate.answer(recall, tok, method, [r | {"answer": "q", "answers": ["q"]} for r in rows], cfg, budgets)
        assert [t["text"] for t in together] == [o["text"] for o in other]


def test_text_controls_change_one_thing(recall, monkeypatch):
    """Saved controls of a text run: another carry at test time equals the arm that has it, and one question per line stays one line."""
    class Few(Letters):
        pad_token_id, eos_token_id = PAD, 1
        __call__ = lambda self, string: {"input_ids": [ord(c) % 57 + 2 for c in string]}

    rows = [{"id": str(i), "article": "A", "paragraph": 0, "place": 0, "answer_tokens": 1, "split": "val", "document": f"Text {i} here.", "question": "who", "answer": "x",
             "answers": ["x"]} for i in range(4)]
    monkeypatch.setattr(evaluate, "load_rows", lambda task, split: rows)
    cfg = {"task": "short_squad", "eval_batch": 4, "eval_columns": 500, "precision": "fp32", "budgets": [1, 2, 6], "extrapolated": [], "primary_budget": 6}
    got = {arm: evaluate.text_rows(recall, Few(), Method(arm, "state"), cfg, "val") for arm in ("coconut", "residual", "residual_first", "identity")}
    assert [r["as_residual_nll"][0] for r in got["coconut"]] == pytest.approx([r["nll"][2] for r in got["residual"]], abs=2e-3)
    assert [r["as_coconut_nll"][0] for r in got["residual_first"]] == pytest.approx([r["nll"][2] for r in got["coconut"]], abs=2e-3)
    assert "as_coconut_em" not in got["coconut"][0] and not any(k.startswith("as_") for k in got["identity"][0]) and len(got["identity"]) == 4
    cost = evaluate.costs(recall, Few(), Method("coconut", "state"), cfg, documents=3, warmup=1)
    assert (cost["write_passes"], cost["read_passes"], cost["documents"], cost["memory_bytes"]) == (6, 1, 2, 4 * cost["memory_elements"]) and "run" not in vars(recall.backbone)
