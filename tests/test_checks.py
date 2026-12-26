"""Focused checks on a tiny random Qwen2 in FP32 without dropout. Runs on CPU in seconds."""

import pytest
import torch
from torch.autograd.functional import jacobian
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from backbone import Backbone, GPT2Backbone
from data import collate
from diagnostics import slot_use, trace
from evaluate import replaced_inputs
from rollout import RULES, LatentReasoner, Rule, State, carry_vector, next_state
from train import lr_factor

BOT, EOT, LATENT, EOS, PAD = 60, 61, 62, 1, 0
ITEMS = [  # already tokenized: question, steps, delimiter + answer + EOS, answer-text flags
    {"question": [5, 6, 7], "steps": [[10, 11], [12]], "answer": [20, 21, EOS], "scored": [0, 1, 0]},
    {"question": [8, 9, 5, 6, 30, 31], "steps": [[13], [14, 15], [16]], "answer": [20, 22, 23, EOS], "scored": [0, 1, 1, 0]},
]
ARMS = {name: RULES[name] for name in ("coconut", "residual", "pause", "agclr", "magnitude", "direction", "residual_stopgrad")}
ARMS["refine"] = Rule(read="refine", alpha=0.5)


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=True, initializer_range=0.2,
    )
    hf = Qwen2ForCausalLM(config).float()
    with torch.no_grad():
        hf.model.norm.weight.copy_(0.5 + 2 * torch.rand(32))  # a nonuniform gain, as in trained models
    return LatentReasoner(Backbone(hf, [BOT, EOT, LATENT]), gated=True).eval()


@pytest.fixture
def gpt2():
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_positions=128, initializer_range=0.2,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    )
    return LatentReasoner(GPT2Backbone(GPT2LMHeadModel(config).float(), [BOT, EOT, LATENT])).eval()


def batch_of(items, remove=1):
    return collate(items, remove, (BOT, EOT, LATENT), PAD)


def suffix_logits(model, st, batch):
    _, h = model._append(st, model.backbone.embed(batch["suffix_ids"]), batch["suffix_mask"])
    return model.backbone.lm_head(h)


def test_coconut_is_plain_feedback_and_first_change_is_at_slot_two(model):
    batch = batch_of(ITEMS[1:])
    ids, mask = batch["prompt_ids"], batch["prompt_mask"]
    core = model.backbone.core

    # Official wrapper: feed the exposed, already normalized last hidden state back as an embedding.
    out = core(inputs_embeds=core.embed_tokens(ids), use_cache=True)
    fed = []
    for _ in range(4):
        fed.append(out.last_hidden_state[:, -1])
        out = core(inputs_embeds=fed[-1][:, None], past_key_values=out.past_key_values, use_cache=True)
    coconut = model.rollout(ids, mask, 4, RULES["coconut"], record=True)
    for (_, x, _), expected in zip(coconut.trace, fed):
        torch.testing.assert_close(x, expected)

    for K in (0, 1):
        c, r = (suffix_logits(model, model.rollout(ids, mask, K, RULES[a]), batch) for a in ("coconut", "residual"))
        assert torch.equal(c, r)

    (s1, x1, z1), (_, x2, _) = model.rollout(ids, mask, 2, RULES["residual"], record=True).trace
    s2 = s1 + z1 - x1
    by_hand = core.norm.weight * s2 / torch.sqrt(s2.pow(2).mean(-1, keepdim=True) + core.norm.variance_epsilon)
    torch.testing.assert_close(x2, by_hand)
    assert not torch.allclose(x2, fed[1], atol=1e-3)


def full_prefix(model, item, K, rule):
    """Reference without cache or padding: recompute the whole prefix for every slot of one example."""
    batch = batch_of([item])
    run, embed = model.backbone.run, model.backbone.embed

    def z_and_h(e):
        T = e.shape[1]
        return run(e, None, torch.ones(1, T, dtype=torch.long), torch.arange(T)[None])[:2]

    e = embed(batch["prompt_ids"])
    st = State(s=z_and_h(e)[0][:, -1], cache=None, mask=None, pos=None)
    for t in range(1, K + 1):
        x = model.read(st, rule)
        added = model.backbone.added(torch.tensor([e.shape[1]]))
        e = torch.cat([e, x[:, None]], dim=1)
        z = z_and_h(e)[0][:, -1]
        st.s, st.x, st.t = next_state(rule.carry, st.s, x, z, t, added=added), x, t + 1
    h = z_and_h(torch.cat([e, embed(batch["suffix_ids"])], dim=1))[1]
    logits = model.backbone.lm_head(h[:, -batch["suffix_ids"].shape[1] :])
    target = batch["suffix_ids"][0, 1:]  # every token after <eot> is supervised
    return logits[0], torch.nn.functional.cross_entropy(logits[0, :-1], target, reduction="sum")


def test_cached_padded_batch_matches_full_prefix(model):
    batch = batch_of(ITEMS)
    assert batch["prompt_ids"][:, -1].tolist() == [BOT, BOT]
    assert batch["suffix_ids"].tolist() == [[EOT, 12, 20, 21, EOS, PAD, PAD, PAD], [EOT, 14, 15, 16, 20, 22, 23, EOS]]
    assert batch["loss_mask"].tolist() == [[0, 1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 1, 1, 1]]
    assert batch["score_mask"].tolist() == [[0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 1, 0]]

    early = model.backbone.core.layers[0].self_attn.q_proj.weight
    grads = {}
    for name, rule in ARMS.items():
        cached = suffix_logits(model, model.rollout(batch["prompt_ids"], batch["prompt_mask"], 3, rule), batch)
        references = [full_prefix(model, item, 3, rule) for item in ITEMS]
        for row, (logits, _) in enumerate(references):
            torch.testing.assert_close(cached[row, : len(logits)], logits, atol=1e-4, rtol=1e-4, msg=name)
        loss, reference_loss = model(batch, 3, rule), sum(loss for _, loss in references)
        torch.testing.assert_close(loss, reference_loss, atol=1e-4, rtol=1e-4)
        grads[name], expected = (torch.autograd.grad(value, early)[0] for value in (loss, reference_loss))
        assert (grads[name] - expected).norm() < 1e-3 * expected.norm(), name

    # The answer-text NLL reads the same positions as the loss: logits one column before each target.
    st = model.rollout(batch["prompt_ids"], batch["prompt_mask"], 3, RULES["coconut"])
    logits = suffix_logits(model, st.fork(), batch).log_softmax(-1)
    nll, rows = model.suffix_nll(st, batch["suffix_ids"], batch["suffix_mask"], batch["score_mask"])
    assert rows.tolist() == [0, 1, 1]
    torch.testing.assert_close(nll, -torch.stack([logits[0, 2, 21], logits[1, 4, 22], logits[1, 5, 23]]))

    # The reads of the two published baselines against their equations, written out by hand.
    trace = model.rollout(batch["prompt_ids"], batch["prompt_mask"], 3, ARMS["agclr"], record=True).trace
    g, memory = model.gate, torch.zeros(2, 32)
    for s, x, _ in trace:
        h = model.backbone.norm(s)
        f, r, w = (torch.sigmoid(g.norm_h(h) @ layer.weight.T) for layer in (g.forget, g.read, g.write))
        torch.testing.assert_close(x, (1 - f) * h + r * memory)
        memory = g.norm_c(memory + w * x)
    trace = model.rollout(batch["prompt_ids"], batch["prompt_mask"], 3, ARMS["refine"], record=True).trace
    torch.testing.assert_close(trace[0][1], model.backbone.norm(trace[0][0]))
    for (_, x, z), (_, x_next, _) in zip(trace, trace[1:]):
        torch.testing.assert_close(x_next, 0.5 * x + 0.5 * model.backbone.norm(z))

    # Stopping the skip changes gradients only.
    full, stopped = (model(batch, 3, RULES[n]) for n in ("residual", "residual_stopgrad"))
    assert torch.equal(full, stopped)
    assert (grads["residual"] - grads["residual_stopgrad"]).norm() > 1e-3 * grads["residual"].norm()


def test_gpt2_position_embedding_is_not_part_of_the_update(gpt2):
    batch = batch_of(ITEMS)
    ids, mask, core = batch["prompt_ids"], batch["prompt_mask"], gpt2.backbone.core
    for name in ("coconut", "residual", "pause"):
        cached = suffix_logits(gpt2, gpt2.rollout(ids, mask, 3, RULES[name]), batch)
        for row, item in enumerate(ITEMS):
            reference = full_prefix(gpt2, item, 3, RULES[name])[0]
            torch.testing.assert_close(cached[row, : len(reference)], reference, atol=1e-4, rtol=1e-4, msg=name)

    # Record what really enters the first block, then rebuild both updates from the block outputs.
    entered = []
    hook = core.h[0].register_forward_pre_hook(lambda module, args: entered.append(args[0]))
    traces = {n: gpt2.rollout(ids, mask, 2, RULES[n], record=True).trace for n in ("coconut", "residual")}
    hook.remove()
    slots = [e[:, 0] for e in entered if e.shape[1] == 1]  # C slots 1 and 2, then R slots 1 and 2
    for n, first in (("coconut", slots[0]), ("residual", slots[2])):
        (s1, x1, z1), (s2, x2, _) = traces[n]
        torch.testing.assert_close(first, x1 + core.wpe(mask.sum(1)))
        torch.testing.assert_close(s2, z1 if n == "coconut" else s1 + (z1 - first))
        torch.testing.assert_close(x2, core.ln_f(s2))
        measured = trace(gpt2, batch, {"horizons": [0, 2]}, RULES[n])
        torch.testing.assert_close(torch.tensor([row[1]["delta_norm"] for row in measured]), (z1 - first).norm(dim=-1))


def test_token_sized_slots_change_only_the_input_length(model):
    batch = batch_of(ITEMS)
    ids, mask, norm = batch["prompt_ids"], batch["prompt_mask"], model.backbone.norm
    pause = model(batch, 3, RULES["pause"])
    model.slot_rms = 0.05

    def fit(h):
        return 0.05 * h / h.pow(2).mean(-1, keepdim=True).sqrt()

    for name in ("coconut", "residual", "magnitude", "direction"):
        trace = model.rollout(ids, mask, 3, RULES[name], record=True).trace
        for s, x, _ in trace:
            torch.testing.assert_close(x, fit(norm(s)), msg=name)
        # The carry uses the vector that entered the first block, so the net update is z - x at the new size.
        s, x, z = trace[0]
        torch.testing.assert_close(trace[1][0], z if name == "coconut" else carry_vector(ARMS[name].carry, s, x, 1) + z - x)
        logits = suffix_logits(model, model.rollout(ids, mask, 3, RULES[name]), batch)
        for row, item in enumerate(ITEMS):
            reference = full_prefix(model, item, 3, RULES[name])[0]
            torch.testing.assert_close(logits[row, : len(reference)], reference, atol=1e-4, rtol=1e-4, msg=name)
    assert torch.equal(model(batch, 3, RULES["pause"]), pause)  # pause slots are token embeddings already


def test_slot_use_controls_and_learning_rate(model):
    cfg = {"eval_batch": 2, "precision": "fp32"}
    items, stage = ITEMS + [ITEMS[0] | {"question": [9, 9]}], {"remove": 1, "latents": 3}
    tok = type("Tok", (), {"pad_token_id": PAD})
    rows = slot_use(model, tok, items, cfg, RULES["residual"], stage)
    for item, row in zip(items, rows):
        batch = batch_of([item])
        torch.testing.assert_close(row["own"], model(batch, 3, RULES["residual"]).item(), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(row["none"], model(batch, 0, RULES["residual"]).item(), atol=1e-3, rtol=1e-3)
        assert min(abs(row["own"] - row[k]) for k in ("swap", "noise")) > 1e-4

    own, other = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]]), -torch.ones(1, 4, 1)
    expected = {"swap": [-1, -1, -1, -1], "swap_1": [-1, 2, 3, 4], "swap_3": [1, 2, -1, 4], "hold_2": [1, 2, 2, 2]}
    for control, values in expected.items():
        assert replaced_inputs(control, own, other).flatten().tolist() == values, control
    assert own.flatten().tolist() == [1, 2, 3, 4]

    cosine, held = ([lr_factor(i, 1000, 0.05, d) for i in range(1000)] for d in ("cosine", "none"))
    assert cosine[:50] == held[:50] and cosine[49] == 1.0 and cosine[-1] < 1e-4
    assert set(held[49:]) == {1.0}


def test_update_equations():
    torch.manual_seed(1)
    d = 8
    gain, W, s, v = 0.5 + 2 * torch.rand(d), torch.randn(d, d), 3 * torch.randn(d), torch.randn(d)
    I = torch.eye(d)

    def norm(s, gain=gain, eps=1e-6):
        return gain * s / torch.sqrt(s.pow(2).mean() + eps)

    def delta(x):
        return torch.tanh(W @ x) + 0.1 * x**2

    def update(name):
        def step(s):
            x = norm(s)
            return next_state(name, s[None], x[None], (x + delta(x))[None], 1)[0]
        return step

    P, D = jacobian(norm, s), jacobian(delta, norm(s))
    plain, skip, stopped = (jacobian(update(n), s) for n in ("x", "s", "s_stopgrad"))
    close = dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(plain, (I + D) @ P, **close)
    torch.testing.assert_close(skip, I + D @ P, **close)
    torch.testing.assert_close(skip - plain, I - P, **close)
    torch.testing.assert_close(skip.T @ v - stopped.T @ v, v, **close)

    # Unit gain, zero epsilon: the residual update is Coconut with step size 1 / r.
    one, r = torch.ones(d), s.pow(2).mean().sqrt()
    x = norm(s, one, 0.0)
    torch.testing.assert_close(norm(s + delta(x), one, 0.0), norm(x + delta(x) / r, one, 0.0), **close)

    # Native gain: M has the length of s along x, D has the length of x along s.
    x = norm(s)
    b = {n: carry_vector(n, s[None], x[None], 1)[0] for n in ("x", "s", "x_long", "s_short")}
    for name, length, direction in (("x_long", s, x), ("s_short", x, s)):
        torch.testing.assert_close(b[name].norm(), length.norm(), **close)
        torch.testing.assert_close(b[name] / b[name].norm(), direction / direction.norm(), **close)
    # M is Coconut with step size 1 / a, for any gain.
    a = s.norm() / x.norm()
    torch.testing.assert_close(norm(b["x_long"] + delta(x), eps=0.0), norm(x + delta(x) / a, eps=0.0), **close)
