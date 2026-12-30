"""Write and read paths of the restricted-recall study.

`write` turns a document and timed events into one memory per slot budget. It takes no query and no answer. `read` answers from
a memory alone, so any number of queries can branch from one write. What a memory holds is the access condition:

    full      the KV of the whole past: document, events and slots
    slot_kv   the KV of the slots in every layer, and nothing else. The writer still attends to the document
    state     one vector x_K. Each transition is a fresh forward pass over its event, if any, and x_t
    vectors   K final hidden vectors of learned write positions (two-segment RMT)

`write_turns` is the same writer under `state` access for a batch of dialogues: one transition per user turn, one memory after each.
"""

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import DynamicCache

from rollout import RULES, State, next_state, step_alpha

CARRY_ARMS = ("coconut", "residual", "residual_step_decay", "residual_first")
BLEND_ARMS = ("gated_blend", "fixed_blend")
ONLINE_ARMS = ("online_rmt", *BLEND_ARMS)  # baselines of the online study. One vector as well, but each with a transition of its own
REFERENCES = ("last_exchange", "whole_dialogue")  # no rules, but the two ends of the online study: every user turn is a write of its own. `state` only
ACCESS = {  # which arms exist under which access condition
    "full": ("direct", "question_only", "pause", *CARRY_ARMS),
    "slot_kv": ("pause", "gist", *CARRY_ARMS),
    "state": ("identity", *CARRY_ARMS, *ONLINE_ARMS),
    "vectors": ("rmt",),
}


@dataclass(frozen=True)
class Method:
    arm: str
    access: str
    gamma: float = 0.5
    mix: float = 0.5  # weight of the new vector in the fixed blend. With 1 it is Coconut

    def __post_init__(self):
        if self.arm not in ACCESS[self.access] + (REFERENCES if self.access == "state" else ()):
            raise ValueError(f"{self.arm} is not defined under {self.access} access")

    @property
    def rule(self):
        return replace(RULES[self.arm], gamma=self.gamma)

    @property
    def blend(self):
        """True if the stored vector is already normalized, so that nothing normalizes it again."""
        return self.arm in BLEND_ARMS

    @property
    def slots(self):
        """False if the number of slots cannot change what the reader gets."""
        return self.arm not in ("direct", "question_only", "identity")


def map_cache(cache, change):
    """A new cache with `change` applied to the keys and values of every layer, each (B, heads, columns, d_head)."""
    new = DynamicCache()
    for layer, (k, v) in enumerate(cache):
        new.update(change(k), change(v), layer)
    return new


@dataclass
class Memory:
    """All that the reader receives. Exactly one of `vectors` and `cache` is set, or none for the question-only control."""

    pos: torch.Tensor  # (B,) logical position of the first reader token
    vectors: torch.Tensor = None  # (B, m, d) first continuous inputs of a fresh reader
    cache: object = None
    mask: torch.Tensor = None  # (B, columns) real columns of the cache
    slots: tuple = ()  # cache columns of the consumed slots, only used by interventions on a full memory

    def take(self, rows):
        """One copy per query. Branches share no state."""
        pick = lambda x: None if x is None else x.index_select(0, rows)
        cache = None if self.cache is None else map_cache(self.cache, pick)
        return replace(self, pos=pick(self.pos), vectors=pick(self.vectors), cache=cache, mask=pick(self.mask))

    def only_slots(self, columns):
        """Keep the KV at these columns in every layer. Logical positions stay, so the reader's own positions do not move."""
        index = torch.tensor(columns, device=self.mask.device)
        cache = map_cache(self.cache, lambda x: x.index_select(2, index))
        return replace(self, cache=cache, mask=self.mask.index_select(1, index), slots=tuple(range(len(columns))))

    def size(self):
        """Numbers and bytes that one example hands to its reader."""
        parts = [self.vectors] if self.vectors is not None else [x for layer in self.cache or () for x in layer]
        return {"memory_elements": sum(x[0].numel() for x in parts), "memory_bytes": sum(x[0].numel() * x.element_size() for x in parts)}


class RecallModel(nn.Module):
    def __init__(self, reasoner, extra=0, gated=False):
        """`extra` learned write positions: every slot of the Gist arm, and all but the first of the RMT arm. `gated`: the gate of the gated blend."""
        super().__init__()
        self.core = reasoner
        table = self.backbone.hf.get_input_embeddings().weight
        known = table[: int(self.backbone.marker_ids.min())].detach()  # same distribution as the markers, independent of arm and seed
        noise = torch.randn(extra, table.shape[1], generator=torch.Generator().manual_seed(2027)).to(known)
        self.extra = nn.Parameter(known.mean(0) + known.std(0) * noise) if extra else None
        self.gate = nn.Linear(2 * table.shape[1], table.shape[1]) if gated else None
        if gated:  # every coordinate starts halfway between the old and the new vector
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    @property
    def backbone(self):
        return self.core.backbone

    # ------------------------------------------------------------------------------------------------- write

    def append(self, st, inputs, mask):
        """Consume (B, T, d) inputs in place. New columns may be padded on either side. Returns z before the final norm, and N(z)."""
        positions = st.pos[:, None] + (mask.cumsum(1) - 1).clamp_min(0)
        st.mask = torch.cat([st.mask, mask.to(st.mask)], dim=1)
        st.pos = st.pos + mask.sum(1).to(st.pos)
        z, h, st.cache = self.backbone.run(inputs, st.cache, st.mask, positions)
        return z, h

    def fresh_pass(self, x, event=None, twice=False):
        """z at the last input of a forward pass with no past, and what the backbone added to that input. The inputs are the event of this
        transition, if there is one, and x. With `twice`, x also stands in front of the event."""
        inputs, mask = x[:, None], torch.ones(len(x), 1, dtype=torch.long, device=x.device)
        if event is not None:
            inputs, mask = torch.cat([self.backbone.embed(event[0]), inputs], 1), torch.cat([event[1], mask], 1)
        if twice:
            inputs, mask = torch.cat([x[:, None], inputs], 1), torch.cat([mask[:, -1:], mask], 1)
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        z, _, _ = self.backbone.run(inputs, None, mask, positions)
        return z[:, -1], self.backbone.added(positions[:, -1])

    def strict_step(self, s, t, rule, event=None):
        """s_{t+1} in the state condition: a forward pass with no past, over the event of this transition and x_t."""
        x = self.backbone.norm(s)
        z, added = self.fresh_pass(x, event)
        return next_state(rule.carry, s, x, z, t, added=added, gamma=rule.gamma), (s, x, z)

    def online_step(self, m, method, event=None):
        """The next stored vector of the online baselines. RMT-1 stores the raw state, reads it in front of the event and writes it behind the
        event. The blends store a normalized u, feed it as it is and move it towards v = N(z), by one half or by a learned gate."""
        if method.arm == "online_rmt":
            x = self.backbone.norm(m)
            z = self.fresh_pass(x, event, twice=True)[0].float()
            return z, (m, x, z)
        z = self.fresh_pass(m, event)[0].float()
        v = self.backbone.norm(z)
        with torch.autocast(m.device.type, enabled=False):
            g = method.mix if method.arm == "fixed_blend" else torch.sigmoid(self.gate(torch.cat([m, v], -1)))
            return (1 - g) * m + g * v, (m, m, z)

    def strict_states(self, s, method, events, last, alphas=None, first=1, trace=None, shared=(), turns=None):
        """[s_first, ..., s_last] from the raw state at `first`. Identity passes s_1 on and ignores events. For the blends the list holds u = N(s).

        The transitions in `shared` add the mean update of the batch, s_{t+1} - alpha_t s_t, to what each document carries over.
        turns, if given, counts the writes of each row, longest first. A row leaves after its last one, so later states have fewer rows.
        """
        states = [self.backbone.norm(s) if method.blend else s]
        for t in range(first, last):
            s, event = states[-1], events.get(t)
            if turns is not None:
                n = sum(k > t for k in turns)
                s, event = s[:n], (event[0][:n], event[1][:n])
            if method.arm != "identity":
                before = s
                if method.arm in ONLINE_ARMS:
                    s, step = self.online_step(s, method, event)
                else:
                    rule = forced(method.rule, t, alphas)
                    s, step = self.strict_step(s, t, rule, event)
                if t in shared:
                    carried = step_alpha(rule.carry, t, rule.gamma) * before.float()
                    s = carried + (s - carried).mean(0, keepdim=True)
                if trace is not None:
                    trace.append((*step, s))
            states.append(s)
        return states

    def write(self, method, document, document_mask, events=None, budgets=(6,), alphas=None, trace=None, shared=()):
        """{K: Memory} for every budget, from one write.

        events = {t: (ids, mask)} arrive right before slot input t. alphas = {t: 0 or 1} overrides the carry at single transitions.
        trace, if a list, collects (s_t, x_t, z_t, s_{t+1}). shared: see strict_states, for the state condition only.
        """
        assert not shared or method.access == "state"
        events, rows = events or {}, len(document)
        if method.arm == "question_only":
            return dict.fromkeys(budgets, Memory(pos=torch.zeros(rows, dtype=torch.long, device=document.device)))
        st = self.core.start(document, document_mask)
        if method.access == "state":
            states = self.strict_states(st.s, method, events, max(budgets), alphas, trace=trace, shared=shared)
            return {K: self.vector_memory(states[K - 1], method) for K in budgets}
        if method.arm in ("rmt", "gist") and events:
            raise ValueError(f"{method.arm} writes once and cannot receive an event afterwards")
        if method.access == "vectors":  # <bot> is the first write position, the learned ones follow
            first, m = self.backbone.norm(st.s)[:, None], max(budgets) - 1
            later = [self.append(st, self.extra[:m].expand(rows, -1, -1), document_mask.new_ones(rows, m))[1]] if m else []
            written = torch.cat([first, *later], 1)
            return {K: Memory(pos=torch.zeros_like(st.pos), vectors=written[:, :K]) for K in budgets}
        return self.cache_memories(st, method, events, budgets, alphas, trace)

    def write_turns(self, method, document, document_mask, events, turns):
        """One Memory with a row for every user turn: all dialogues after turn 1, then those that have a turn 2, and so on.

        The document is the first utterance, and the event of transition t brings turn t + 1. `turns` counts the turns of each dialogue, longest
        first. A dialogue leaves the batch after its last turn, so padding never updates a memory.
        """
        assert method.access == "state" and list(turns) == sorted(turns, reverse=True) and turns[0] == len(events) + 1
        first = self.core.start(document, document_mask).s
        return self.vector_memory(torch.cat(self.strict_states(first, method, events, turns[0], turns=turns)), method)

    def vector_memory(self, s, method=None):
        """The first input of the reader, consumed once: x = N(s), or the stored vector of a blend as it is."""
        x = s if method is not None and method.blend else self.backbone.norm(s)
        return Memory(pos=torch.zeros(len(s), dtype=torch.long, device=s.device), vectors=x[:, None])

    def cache_memories(self, st, method, events, budgets, alphas, trace):
        """The growing cache of the original Coconut. Slot columns are tracked one by one, because events may lie between them."""
        columns, memories, ones = [], {}, st.mask.new_ones(len(st.mask), 1)
        if method.arm == "direct":
            for t in sorted(events):
                self.append(st, self.backbone.embed(events[t][0]), events[t][1])
            return dict.fromkeys(budgets, Memory(pos=st.pos, cache=st.cache, mask=st.mask))
        for t in range(1, max(budgets) + 1):
            if t in events:
                self.append(st, self.backbone.embed(events[t][0]), events[t][1])
            x = self.extra[t - 1].expand(len(ones), -1) if method.arm == "gist" else self.core.read(st, method.rule)
            z = self.append(st, x[:, None], ones)[0][:, 0]
            columns.append(st.mask.shape[1] - 1)
            if t in budgets:
                full = Memory(pos=st.pos, cache=st.cache, mask=st.mask, slots=tuple(columns))
                memories[t] = full.only_slots(columns) if method.access == "slot_kv" else full
            if t < max(budgets) and method.arm in CARRY_ARMS:
                rule, before = forced(method.rule, t, alphas), st.s
                st.s = next_state(rule.carry, before, x, z, t, added=self.backbone.added(st.pos - 1), gamma=rule.gamma)
                if trace is not None:
                    trace.append((before, x, z, st.s))
        return memories

    # -------------------------------------------------------------------------------------------------- read

    def read(self, memory, ids, mask):
        """Normalized outputs at the reader tokens, and the reader's own state for decoding. The memory is left unchanged."""
        inputs, m, cache, seen = self.backbone.embed(ids), 0, memory.cache, memory.mask
        if memory.vectors is not None:
            m = memory.vectors.shape[1]
            inputs, mask = torch.cat([memory.vectors.to(inputs), inputs], 1), torch.cat([mask.new_ones(len(mask), m), mask], 1)
        if cache is None:
            seen = mask[:, :0]
        else:
            cache = map_cache(cache, lambda x: x)
        st = State(s=None, cache=cache, mask=seen, pos=memory.pos)
        _, h = self.append(st, inputs, mask)
        return h[:, m:], st

    def next_logits(self, memory, ids, mask):
        """FP32 logits of the first answer token. The suffix is padded on the left and ends with the delimiter."""
        return self.backbone.lm_head(self.read(memory, ids, mask)[0][:, -1])

    def answer_nll(self, memory, batch):
        """-log p of every answer token given the ones before it, and the suffix row of each."""
        h, _ = self.read(memory, batch["suffix"], batch["suffix_mask"])
        keep = batch["answer_mask"][:, 1:].bool()
        logits = self.backbone.lm_head(h[:, :-1][keep])
        return F.cross_entropy(logits, batch["suffix"][:, 1:][keep], reduction="none"), keep.nonzero()[:, 0]

    def forward(self, method, batch, K):
        """Weighted sum of the answer loss. The trainer divides it by the weight of the effective batch."""
        memory = self.write(method, **batch["write"], budgets=(K,))[K]
        if len(batch["owner"]) != len(memory.pos):
            memory = memory.take(batch["owner"])
        nll, rows = self.answer_nll(memory, batch)
        return (nll * batch["weight"][rows]).sum()

    @torch.no_grad()
    def generate(self, memory, ids, mask, limit, eos, pad):
        """Greedy decoding after a complete query. Returns (B, L) ids padded after EOS."""
        h, st = self.read(memory, ids, mask)
        done, out = torch.zeros(len(ids), dtype=torch.bool, device=ids.device), []
        for _ in range(limit):
            token = self.backbone.lm_head(h[:, -1]).argmax(-1).masked_fill(done, pad)
            out.append(token)
            done = done | (token == eos)
            if done.all():
                break
            _, h = self.append(st, self.backbone.embed(token[:, None]), mask.new_ones(len(ids), 1))
        return torch.stack(out, 1)


def forced(rule, t, alphas):
    """The rule of a transition, or C (0) or R (1) where `alphas` overrides it."""
    return rule if not alphas or t not in alphas else replace(rule, carry={0: "x", 1: "s"}[alphas[t]])

