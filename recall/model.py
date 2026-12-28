"""Write and read paths of the restricted-recall study.

`write` turns a document and timed events into one memory per slot budget. It takes no query and no answer. `read` answers from
a memory alone, so any number of queries can branch from one write. What a memory holds is the access condition:

    full      the KV of the whole past: document, events and slots
    slot_kv   the KV of the slots in every layer, and nothing else. The writer still attends to the document
    state     one vector x_K. Each transition is a fresh forward pass over its event, if any, and x_t
    vectors   K final hidden vectors of learned write positions (two-segment RMT)
"""

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import DynamicCache

from rollout import RULES, State, next_state, step_alpha

CARRY_ARMS = ("coconut", "residual", "residual_step_decay", "residual_first")
ACCESS = {  # which arms exist under which access condition
    "full": ("direct", "question_only", "pause", *CARRY_ARMS),
    "slot_kv": ("pause", "gist", *CARRY_ARMS),
    "state": ("identity", *CARRY_ARMS),
    "vectors": ("rmt",),
}


@dataclass(frozen=True)
class Method:
    arm: str
    access: str
    gamma: float = 0.5

    def __post_init__(self):
        if self.arm not in ACCESS[self.access]:
            raise ValueError(f"{self.arm} is not defined under {self.access} access")

    @property
    def rule(self):
        return replace(RULES[self.arm], gamma=self.gamma)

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
    def __init__(self, reasoner, extra=0):
        """`extra` learned write positions: every slot of the Gist arm, and all but the first of the RMT arm."""
        super().__init__()
        self.core = reasoner
        table = self.backbone.hf.get_input_embeddings().weight
        known = table[: int(self.backbone.marker_ids.min())].detach()  # same distribution as the markers, independent of arm and seed
        noise = torch.randn(extra, table.shape[1], generator=torch.Generator().manual_seed(2027)).to(known)
        self.extra = nn.Parameter(known.mean(0) + known.std(0) * noise) if extra else None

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

    def strict_step(self, s, t, rule, event=None):
        """s_{t+1} in the state condition: a forward pass with no past, over the event of this transition and x_t."""
        x = self.backbone.norm(s)
        inputs, mask = x[:, None], torch.ones(len(s), 1, dtype=torch.long, device=s.device)
        if event is not None:
            inputs, mask = torch.cat([self.backbone.embed(event[0]), inputs], 1), torch.cat([event[1], mask], 1)
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        z, _, _ = self.backbone.run(inputs, None, mask, positions)
        return next_state(rule.carry, s, x, z[:, -1], t, added=self.backbone.added(positions[:, -1]), gamma=rule.gamma), (s, x, z[:, -1])

    def strict_states(self, s, method, events, last, alphas=None, first=1, trace=None, shared=()):
        """[s_first, ..., s_last] from the raw state at `first`. Identity passes s_1 on and ignores events.

        The transitions in `shared` add the mean update of the batch, s_{t+1} - alpha_t s_t, to what each document carries over.
        """
        states = [s]
        for t in range(first, last):
            if method.arm != "identity":
                rule, before = forced(method.rule, t, alphas), s
                s, step = self.strict_step(s, t, rule, events.get(t))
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
            return {K: self.vector_memory(states[K - 1]) for K in budgets}
        if method.arm in ("rmt", "gist") and events:
            raise ValueError(f"{method.arm} writes once and cannot receive an event afterwards")
        if method.access == "vectors":  # <bot> is the first write position, the learned ones follow
            first, m = self.backbone.norm(st.s)[:, None], max(budgets) - 1
            later = [self.append(st, self.extra[:m].expand(rows, -1, -1), document_mask.new_ones(rows, m))[1]] if m else []
            written = torch.cat([first, *later], 1)
            return {K: Memory(pos=torch.zeros_like(st.pos), vectors=written[:, :K]) for K in budgets}
        return self.cache_memories(st, method, events, budgets, alphas, trace)

    def vector_memory(self, s):
        """x = N(s), consumed once, as the first input of the reader."""
        return Memory(pos=torch.zeros(len(s), dtype=torch.long, device=s.device), vectors=self.backbone.norm(s)[:, None])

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

