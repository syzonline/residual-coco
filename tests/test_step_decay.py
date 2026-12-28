"""The rules between Coconut and Residual Coconut: algebra, cached gradients, and one cycle from training to the report."""

import csv
import gzip
import json
import random
import sys

import pytest
import torch
import yaml
from torch.testing import assert_close

import analyze_step_decay
import diagnostics
import evaluate
import rollout
import train
from checkpoints import load_trained
from config import RECORDS, RESULTS, ROOT, WORKSPACE, load_config, read_rows, run_dir
from data import encode, load_records
from rollout import RULES, effective_carry, next_state
from test_checks import ITEMS, batch_of, gpt2, model, suffix_logits  # noqa: F401, the first two and last are helpers

ALPHAS = {  # five transitions at six slots
    "coconut": [0, 0, 0, 0, 0], "residual": [1, 1, 1, 1, 1],
    "residual_first": [1, 0, 0, 0, 0], "residual_step_decay": [1, 0.5, 0.25, 0.125, 0.0625],
}
INSIDE = ("residual", "residual_first", "residual_step_decay")  # identical up to slot 2


def by_hand(arm, t, s, x, z, p):
    """The brief's recurrence without rollout.py: mix the two next states, with p taken out of the net update."""
    alpha, update = ALPHAS[arm][t - 1], z - (x + p)
    return (1 - alpha) * (x + p + update) + alpha * (s + update)


def test_update_equations_and_transition_index(gpt2, monkeypatch):
    batch = batch_of(ITEMS)
    ids, mask, core = batch["prompt_ids"], batch["prompt_mask"], gpt2.backbone.core
    for arm, expected in ALPHAS.items():
        assert RULES[arm].alphas(6) == expected and RULES[arm].alphas(1) == RULES[arm].alphas(0) == []
        trace = gpt2.rollout(ids, mask, 6, RULES[arm], record=True).trace
        for t in range(1, 6):
            (s, x, z), (s_next, x_next, _) = trace[t - 1], trace[t]
            p = core.wpe(mask.sum(1) + t - 1)
            assert p.norm(dim=-1).min() > 0.1
            assert_close(s_next, by_hand(arm, t, s, x, z, p))
            assert_close(x_next, core.ln_f(s_next))
            assert_close(s_next, effective_carry(RULES[arm].carry, s, x, t, added=p) + z - x - p)

    seen, original = [], rollout.next_state
    monkeypatch.setattr(rollout, "next_state", lambda *args: seen.append(args[4]) or original(*args))
    for K in (0, 1, 2, 6, 2):  # K - 1 transitions, and the index starts again in every rollout
        seen.clear()
        gpt2.rollout(ids, mask, K, RULES["residual_step_decay"])
        assert seen == list(range(1, K))

    s, x, z, p = torch.randn(4, 3, 8, generator=torch.Generator().manual_seed(0))
    for t in range(1, 6):  # the endpoints take the original numerical paths
        decayed = {gamma: next_state("s_decay", s, x, z, t, added=p, gamma=gamma) for gamma in (0.0, 1.0)}
        assert torch.equal(decayed[1.0], next_state("s", s, x, z, t, added=p))
        assert torch.equal(decayed[0.0], next_state("s_first", s, x, z, t, added=p))
        assert t == 1 or decayed[0.0] is z


def test_rules_agree_until_the_third_input(gpt2):
    batch = batch_of(ITEMS)
    ids, mask, early = batch["prompt_ids"], batch["prompt_mask"], gpt2.backbone.core.h[0].attn.c_attn.weight
    logits = {(arm, K): suffix_logits(gpt2, gpt2.rollout(ids, mask, K, RULES[arm]), batch) for arm in ALPHAS for K in (0, 1, 2)}
    grads = {arm: torch.autograd.grad(gpt2(batch, 2, RULES[arm]), early)[0] for arm in ALPHAS}
    for arm in INSIDE:
        assert all(torch.equal(logits[arm, K], logits["coconut", K]) for K in (0, 1))
        assert torch.equal(logits[arm, 2], logits["residual", 2]) and torch.equal(grads[arm], grads["residual"])
    assert not torch.allclose(logits["residual", 2], logits["coconut", 2], atol=1e-3)

    inputs = {arm: [x for _, x, _ in gpt2.rollout(ids, mask, 3, RULES[arm], record=True).trace] for arm in INSIDE}
    for first, second in (("residual", "residual_first"), ("residual_first", "residual_step_decay"), ("residual", "residual_step_decay")):
        assert torch.equal(inputs[first][0], inputs[second][0]) and torch.equal(inputs[first][1], inputs[second][1])
        assert not torch.allclose(inputs[first][2], inputs[second][2], atol=1e-3)


def recompute(net, item, K, arm, newest):
    """Reference without cache or padding: run the whole prefix again for every slot and update the state by hand.

    With `newest`, older slots are left out of the sequence instead of being masked. Later positions keep their numbers.
    """
    batch, backbone = batch_of([item]), net.backbone
    prompt, suffix = (backbone.embed(batch[name]) for name in ("prompt_ids", "suffix_ids"))
    P, slots = prompt.shape[1], []

    def z_and_h(*tail):  # (first position, vectors) pairs that follow the prompt
        e = torch.cat([prompt, *(v for _, v in tail)], dim=1)
        positions = torch.cat([torch.arange(P), *(torch.arange(at, at + v.shape[1]) for at, v in tail)])
        return backbone.run(e, None, torch.ones(1, e.shape[1], dtype=torch.long), positions[None])[:2]

    s = z_and_h()[0][:, -1]
    for t in range(1, K + 1):
        x, p = backbone.final_norm(s), backbone.core.wpe.weight[P + t - 1] if hasattr(backbone.core, "wpe") else 0.0
        slots = ([] if newest else slots) + [(P + t - 1, x[:, None])]
        if t < K:
            s = by_hand(arm, t, s, x, z_and_h(*slots)[0][:, -1], p)
    h = z_and_h(*slots, (P + K, suffix))[1][:, -suffix.shape[1] :]
    logits = backbone.lm_head(h)[0]
    return logits, torch.nn.functional.cross_entropy(logits[:-1], batch["suffix_ids"][0, 1:], reduction="sum")


@pytest.mark.parametrize("newest", [False, True])  # older slots visible, or hidden from later slots and from the answer
@pytest.mark.parametrize("kind", ["gpt2", "model"])  # with and without an added position embedding
def test_cached_padded_batch_matches_independent_recomputation(kind, newest, request):
    net, batch = request.getfixturevalue(kind), batch_of(ITEMS)
    net.newest_only = newest
    early = net.backbone.core.h[0].attn.c_attn.weight if kind == "gpt2" else net.backbone.core.layers[0].self_attn.q_proj.weight
    for arm in ALPHAS:
        cached = suffix_logits(net, net.rollout(batch["prompt_ids"], batch["prompt_mask"], 4, RULES[arm]), batch)
        references = [recompute(net, item, 4, arm, newest) for item in ITEMS]
        for row, (logits, _) in enumerate(references):
            assert_close(cached[row, : len(logits)], logits, atol=1e-4, rtol=1e-4, msg=arm)
        loss, expected = net(batch, 4, RULES[arm]), sum(loss for _, loss in references)
        assert_close(loss, expected, atol=1e-4, rtol=1e-4)
        ours, reference = (torch.autograd.grad(value, early)[0] for value in (loss, expected))
        assert (ours - reference).norm() < 1e-3 * reference.norm(), arm


# ------------------------------------------------------------------------------------ from training to the report


@pytest.fixture(scope="module")
def tiny_config():
    """A tiny GPT-2 checkpoint with its own tokenizer, a few sums as data, and the real study config made small."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

    rng, texts = random.Random(0), []
    for split, count in (("train", 24), ("val", 7), ("test", 5)):
        rows = []
        for i in range(count):
            total, steps = rng.randint(1, 9), []
            for _ in range(1 + i % 4):
                more = rng.randint(1, 9)
                steps.append(f"<<{total}+{more}={total + more}>>")
                total += more
            question = f"Item {i} of {split}: add {', '.join(s.split('=')[0][2:] for s in steps)}. What is the total?"
            key = f"gsm_aug-{split}-{i:06d}"
            rows.append({"id": key, "source_id": key, "split": split, "question": question, "steps": steps, "answer": str(total)})
        (RECORDS / "gsm_aug").mkdir(parents=True, exist_ok=True)
        (RECORDS / "gsm_aug" / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        texts += [r["question"] + "\n" + "\n".join(r["steps"]) + "\n### " + r["answer"] for r in rows]
    (RECORDS / "gsm_aug" / "train_order.json").write_text(json.dumps([f"gsm_aug-train-{i:06d}" for i in range(24)]))

    folder = WORKSPACE / "models" / "gpt2"
    folder.mkdir(parents=True)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(texts, vocab_size=320, special_tokens=["<|endoftext|>"], show_progress=False)
    bpe.save_model(str(folder))
    tok = GPT2TokenizerFast(vocab_file=str(folder / "vocab.json"), merges_file=str(folder / "merges.txt"))
    tok.save_pretrained(folder)
    torch.manual_seed(0)
    size = dict(vocab_size=len(tok), n_embd=32, n_layer=2, n_head=4, n_positions=512, initializer_range=0.2)
    GPT2LMHeadModel(GPT2Config(**size, bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)).save_pretrained(folder)

    cfg = load_config(ROOT / "configs" / "gpt2_step_decay.yaml")
    del cfg["name"]
    cfg |= {"batch_size": 8, "micro_batch": 4, "eval_batch": 3, "precision": "fp32", "seeds": [17], "probe_size": 5, "slot_probe_every": 2}
    path = WORKSPACE / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg | {"max_new_tokens": {"answer": 5, "cot": 5}}))
    return path


def test_train_resume_evaluate_fork_and_report(tiny_config, monkeypatch, capsys):
    arm = "residual_step_decay"

    def run(module, *args, config=tiny_config, seed=("--seed", "17")):
        monkeypatch.setattr(sys, "argv", [module.__name__, "--config", str(config), *seed, *args])
        module.main()
        return capsys.readouterr().out

    run(train, "--arm", "warmup")
    order = train.epoch_order

    def interrupt(n, seed, stage, epoch):
        if stage == 3:
            raise KeyboardInterrupt
        return order(n, seed, stage, epoch)

    monkeypatch.setattr(train, "epoch_order", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(train, "--arm", arm)
    monkeypatch.setattr(train, "epoch_order", order)
    assert "resuming after stage 2 of 4" in run(train, "--arm", arm)

    # The resumed run used the intended coefficients and ends with the weights of an uninterrupted one.
    folder = run_dir(load_config(tiny_config), arm, 17)
    logged = {r["stage"]: r["transition_alphas"] for r in read_rows(folder / "log.jsonl") if "transition_alphas" in r}
    assert logged == {1: [1], 2: [1, 0.5, 0.25], 3: ALPHAS[arm], 4: ALPHAS[arm]}
    saved = json.loads((folder / "run.json").read_text())
    assert saved["rule"]["gamma"] == 0.5 and saved["transition_alphas"] == ALPHAS[arm]
    straight = tiny_config.with_name("tiny_straight.yaml")
    straight.write_text(tiny_config.read_text())
    monkeypatch.setenv("RC_KEEP_CHECKPOINTS", "1")  # the uninterrupted run also keeps what is normally deleted
    run(train, "--arm", arm, config=straight)
    monkeypatch.delenv("RC_KEEP_CHECKPOINTS")
    chosen = json.loads((run_dir(load_config(straight), arm, 17) / "selection.json").read_text())["epoch"]
    kept = {p.name for p in (run_dir(load_config(straight), arm, 17) / "extra").iterdir()}
    assert kept == {"stage1.pt", "stage2.pt", "stage3.pt", f"epoch{3 - chosen}.pt"} and not (folder / "extra").exists()
    weights = [torch.load(run_dir(load_config(c), arm, 17) / "best.pt", weights_only=True) for c in (tiny_config, straight)]
    assert all(torch.equal(weights[0][name], weights[1][name]) for name in weights[0])
    assert not list(folder.glob("stage*.pt")) and not list(folder.glob("epoch*.pt"))

    # Slot losses after stages 2 and 3, on the text that the stage keeps. Stage 1 has two slots, so no control applies.
    assert not (folder / "stage1_slots.jsonl").exists()
    for stage in (2, 3):
        rows = read_rows(folder / f"stage{stage}_slots.jsonl")
        assert len(rows) == 7 and all({"own", "hold_2", "swap_4"} <= set(r) for r in rows)
        assert any(abs(r["own"] - r["hold_2"]) > 1e-4 for r in rows) and any(abs(r["own"] - r["swap_4"]) > 1e-4 for r in rows)

    # A finished run is reused only while its settings match the config.
    assert "is complete" in run(train, "--arm", arm)
    text = tiny_config.read_text()
    tiny_config.write_text(text.replace("step_decay_gamma: 0.5", "step_decay_gamma: 0.25"))
    for module, extra in ((train, ()), (evaluate, ("--split", "val", "--suite", "core"))):
        with pytest.raises(SystemExit, match="step_decay_gamma"):
            run(module, "--arm", arm, *extra)
    tiny_config.write_text(text.replace("visible_slots: all", "visible_slots: newest"))
    with pytest.raises(SystemExit, match="visible_slots"):
        run(train, "--arm", arm)
    tiny_config.write_text(text)

    suites = ("--split", "val", "--suite", "core", "horizon", "controls", "per_slot", "step_cross")
    run(evaluate, "--arm", arm, *suites)
    assert "already complete" in run(evaluate, "--arm", arm, *suites, "--missing")
    scores = {p.stem: [{k: v for k, v in r.items() if k != "condition"} for r in read_rows(p)] for p in (folder / "eval" / "val").glob("*.jsonl")}
    assert len(scores["core"]) == 7 and scores["core"] == scores["K6"] == scores[f"rule_{arm}"]
    assert {"swap_2", "swap_4", "swap_6", "hold_2", "K12", "rule_coconut", "rule_residual", "rule_residual_first"} <= set(scores)
    assert all(r["donor_id"] != r["id"] for r in scores["swap_4"])

    run(diagnostics, "--arm", arm, "--probe", "trace", "fork", "routes", "readout")
    forks = {(r["id"], r["at"], r["branch"]): r for r in read_rows(folder / "diagnostics" / "fork.jsonl")}
    assert {(at, branch) for _, at, branch in forks} == {(at, branch) for at in (1, 3, 5) for branch in ("native", "0", "1")}
    for (key, at, branch), r in forks.items():
        native = forks[key, at, "native"]
        assert native["alpha"] == ALPHAS[arm][at - 1]
        assert native["nll"] == pytest.approx(r["whole_nll"], abs=1e-4) and native["text"] == r["whole_text"]
        assert (r["next_read_turn_deg"] < 1e-3) == (r["alpha"] == native["alpha"])
    trace = [r for r in read_rows(folder / "diagnostics" / "trace.jsonl") if r["t"] in (1, 2, 3)]
    assert all(r["alpha"] == ALPHAS[arm][r["t"] - 1] and r["r_b"] >= r["q_b"] > 0 for r in trace)

    # Cutting nothing is the plain run, and cutting both routes is what a model with hidden slots does.
    cfg, records = load_config(tiny_config), load_records("gsm_aug", "val")
    routes = {(r["carry"], r["route"], r["id"]): r["nll"] for r in read_rows(folder / "diagnostics" / "routes.jsonl")}
    own = {cut: {i: v for (carry, route, i), v in routes.items() if (carry, route) == ("own", cut)} for cut in diagnostics.ROUTES}
    hidden, tok = load_trained(cfg, arm, 17)
    hidden.newest_only = True
    alone = evaluate.run_condition(hidden, tok, records, encode(records, tok), cfg, RULES[arm], 6)
    for rows, cut in ((scores["core"], "intact"), (alone, "both")):
        nll = {r["id"]: r["nll"] for r in rows}
        assert len(own[cut]) == 5 and all(v == pytest.approx(nll[i], abs=1e-4) for i, v in own[cut].items())
    assert all(any(abs(v - own["intact"][i]) > 1e-4 for i, v in own[cut].items()) for cut in ("slots", "answer", "both"))
    said = read_rows(folder / "diagnostics" / "readout.jsonl")
    steps = {r["id"]: len(r["steps"]) for r in records}
    assert len(said) == sum(steps[i] for i in own["intact"]) and all(len(r["rank"]) == 6 and min(r["rank"]) >= 0 for r in said)

    # The report names every requested arm, finished or not.
    run(analyze_step_decay, "--split", "val", seed=())
    out = RESULTS / "tiny" / "val"
    with open(out / "main.csv") as f:
        table = {r["arm"]: r for r in csv.DictReader(f)}
    assert set(table) == {"C", "R", "First", "StepDecay", "Pause", "Direct", "Explicit CoT"}
    assert table["StepDecay"]["seeds"] == "1" and table["C"]["seeds"] == "0" and table["C"]["EM %"] == ""
    report = (out / "report.md").read_text()
    assert "| C | pending |" in report and "| primary | StepDecay − C | 0 |" in report
    assert all(part in report for part in ("| the carry |", "| result of step |", "| gain after slot 4 |", "| arm | loss 1.1 |"))
    with gzip.open(out / "predictions.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    swapped = next(r for r in rows if r["intervention"] == "swap_4")
    assert swapped["trained_slots"] == swapped["evaluated_slots"] == 6 and swapped["donor_id"] and "nll" in swapped
