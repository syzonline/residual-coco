"""The latent loop and the pure update functions. Training and inference both import this file.

Slot t reads x_t, runs the backbone up to the final norm N and gets z_t. The net update is
D_t = z_t - x_t. Every arm is a carry b_t plus that update, s_{t+1} = b_t + D_t, and a read of s_{t+1}.
"""

from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from torch import nn

from backbone import fork_cache


# ---------------------------------------------------------------------------------------- pure updates


def length_ratio(s, x):
    """a_t = |s_t| / |x_t| per row in FP32. The floor only matters for an all-zero read."""
    return s.norm(dim=-1, keepdim=True) / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def carry_vector(name, s, x, t, schedule=()):
    """b_t, the vector the net update is added to. s and x are (B, d) in FP32, t is 1-based."""
    if name == "x":  # Coconut
        return x
    if name == "s":  # Residual Coconut
        return s
    if name == "s_stopgrad":  # same value as "s", no gradient along the explicit skip
        return s.detach()
    if name == "x_long":  # length of s, direction of x
        return length_ratio(s, x) * x
    if name == "s_short":  # length of x, direction of s
        return s / length_ratio(s, x)
    if name == "x_scheduled":  # "x_long" with one fixed ratio per step. Later steps reuse the last one.
        return schedule[min(t, len(schedule)) - 1] * x
    if name == "s_first_short":  # "s" after removing the length of the first raw state only
        return s / length_ratio(s, x) if t == 1 else s
    raise ValueError(name)


def step_alpha(name, t, gamma=0.5):
    """alpha_t: 0 is Coconut's update after slot t, 1 is Residual Coconut's. It depends on the 1-based slot index alone.

    None for the other carries, which do not lie between the two.
    """
    if name == "x":
        return 0.0
    if name == "s":
        return 1.0
    if name == "s_first":  # Residual Coconut after slot 1, Coconut afterwards
        return float(t == 1)
    if name == "s_decay":
        return 1.0 if t == 1 else float(gamma) ** (t - 1)
    return None


def next_state(name, s, x, z, t, schedule=(), added=0.0, gamma=0.5):
    """s_{t+1} in FP32, (1 - alpha_t) z_t + alpha_t (s_t + D_t) for the rules between C and R.

    alpha_t = 0 returns z itself, so it matches plain feedback bit for bit. alpha_t = 1 takes R's own path.
    `added` is what the backbone adds to x before its first block (GPT-2's position embedding, else 0).
    """
    s, x, z = s.float(), x.float(), z.float()
    alpha = step_alpha(name, t, gamma)
    if alpha == 0.0:
        return z
    if alpha is None:
        return carry_vector(name, s, x, t, schedule) + (z - x - added)
    if alpha == 1.0:
        return s + (z - x - added)
    return z + alpha * (s - x - added)


def effective_carry(name, s, x, t, schedule=(), added=0.0, gamma=0.5):
    """b_t with s_{t+1} = b_t + D_t exactly: (1 - alpha_t)(x_t + p_t) + alpha_t s_t between C and R.

    For C this includes the position embedding p_t, which carry_vector leaves out.
    """
    alpha = step_alpha(name, t, gamma)
    if alpha is None:
        return carry_vector(name, s, x, t, schedule)
    return (1 - alpha) * (x + added) + alpha * s


@dataclass(frozen=True)
class Rule:
    """What crosses a latent boundary: the carry in the raw state and how the next input is read."""

    carry: str = "x"
    read: str = "norm"  # norm | pause | gate | refine
    alpha: float = 0.0  # refine only
    schedule: tuple = ()  # x_scheduled only
    gamma: float = 0.5  # s_decay only, set by step_decay_gamma in the config

    def alphas(self, K):
        """Coefficients of the K - 1 transitions between K slots. None if the state is never read."""
        return None if self.read == "pause" else [step_alpha(self.carry, t, self.gamma) for t in range(1, K)]


RULES = {
    "coconut": Rule(),
    "residual": Rule("s"),
    "magnitude": Rule("x_long"),
    "direction": Rule("s_short"),
    "residual_stopgrad": Rule("s_stopgrad"),
    "fixed_magnitude": Rule("x_scheduled"),
    "residual_first_short": Rule("s_first_short"),
    "residual_first": Rule("s_first"),
    "residual_step_decay": Rule("s_decay"),
    "pause": Rule(read="pause"),
    "agclr": Rule(read="gate"),
    "direct": Rule(),  # same curriculum with zero slots, so the rule is never used
    "warmup": Rule(),  # explicit CoT, zero slots
}


class ConceptGate(nn.Module):
    """AGCLR eqs. 1-4 (arXiv 2606.07720), applied to N(z) before it fills a slot.

    The paper prints no bias and no initialization, so the gates are bias-free PyTorch-default linears.
    The two LayerNorms are separate and affine. Adds 3 d^2 + 4 d parameters.
    """

    def __init__(self, d):
        super().__init__()
        self.forget, self.read, self.write = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.norm_h, self.norm_c = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, h, c):
        with torch.autocast(h.device.type, enabled=False):
            h, c = h.float(), c.float()
            q = self.norm_h(h)
            u = (1 - torch.sigmoid(self.forget(q))) * h + torch.sigmoid(self.read(q)) * c
            return u, self.norm_c(c + torch.sigmoid(self.write(q)) * u)


# --------------------------------------------------------------------------------------------- rollout


@dataclass
class State:
    """Everything a rollout needs to continue. Nothing here is shared between examples."""

    s: torch.Tensor  # (B, d) raw state that the next slot reads, FP32
    cache: object  # per-layer KV of all consumed positions
    mask: torch.Tensor  # (B, C) 1 on real positions
    pos: torch.Tensor  # (B,) RoPE index of the next position
    t: int = 1  # next slot to consume, 1-based
    x: torch.Tensor = None  # (B, d) input of the last consumed slot
    z: torch.Tensor = None  # (B, d) its output before the final norm
    memory: torch.Tensor = None  # (B, d) AGCLR concept stream
    trace: list = field(default_factory=list)  # (s_t, x_t, z_t) per slot when recording

    def fork(self):
        return replace(self, cache=fork_cache(self.cache), trace=list(self.trace))


def hide(mask, first, last=None):
    """A copy of an attention mask in which the columns first..last-1 cannot be attended to."""
    mask = mask.clone()
    mask[:, first:last] = 0
    return mask


class LatentReasoner(nn.Module):
    def __init__(self, backbone, gated=False, slot_rms=None, newest_only=False):
        super().__init__()
        self.backbone = backbone
        self.slot_rms = slot_rms  # None: slots receive N(s) as is. A number: rescaled to this RMS, for every arm
        self.newest_only = newest_only  # True: older slots are hidden from later slots and from the answer
        self.gate = ConceptGate(backbone.core.config.hidden_size) if gated else None

    def _append(self, st, inputs, mask):
        """Consume (B, T, d) inputs in place: extend cache, mask and positions. Returns z and N(z)."""
        T = inputs.shape[1]
        st.mask = torch.cat([st.mask, mask.to(st.mask)], dim=1)
        positions = st.pos[:, None] + torch.arange(T, device=st.pos.device)
        st.pos = st.pos + mask.sum(1).to(st.pos)
        z, h, st.cache = self.backbone.run(inputs, st.cache, st.mask, positions)
        return z, h

    def start(self, prompt_ids, prompt_mask):
        """Prefill through <bot>. Prompts are left-padded, so <bot> is the last column of every row."""
        positions = (prompt_mask.cumsum(1) - 1).clamp_min(0)
        z, _, cache = self.backbone.run(self.backbone.embed(prompt_ids), None, prompt_mask, positions)
        return State(s=z[:, -1].float(), cache=cache, mask=prompt_mask, pos=prompt_mask.sum(1))

    def read(self, st, rule):
        """x_t, the vector that enters the first block at slot st.t. Applies N exactly once."""
        if rule.read == "pause":
            slot = self.backbone.marker_ids[2].expand(st.s.shape[0])
            return self.backbone.embed(slot)
        h = self.backbone.norm(st.s)
        if rule.read == "gate":
            memory = torch.zeros_like(h) if st.memory is None else st.memory
            h, st.memory = self.gate(h, memory)
        if self.slot_rms is not None:
            h = h * (self.slot_rms / h.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12))
        if rule.read == "refine" and st.t > 1:  # Wang et al. eq. 3, x_1 unchanged
            h = rule.alpha * st.x + (1 - rule.alpha) * h
        return h

    def consume(self, st, rule, forced=None, record=False):
        """Run slot st.t so that its KV is visible to every later position."""
        x = self.read(st, rule) if forced is None else forced
        if self.newest_only and st.t > 1:  # hide the previous slot for good, so that only the state remembers it
            st.mask = hide(st.mask, st.mask.shape[1] - 1)
        z, _ = self._append(st, x[:, None], torch.ones_like(st.mask[:, :1]))
        st.x, st.z = x, z[:, 0]
        if record:
            st.trace.append((st.s, st.x, st.z))

    def advance(self, st, rule):
        """Transition from slot st.t to slot st.t + 1."""
        added = self.backbone.added(st.pos - 1)  # st.pos is already past the slot that was just consumed
        st.s = next_state(rule.carry, st.s, st.x, st.z, st.t, rule.schedule, added, rule.gamma)
        st.t += 1

    def continue_slots(self, st, K, rule, inputs=None, record=False):
        """Consume slots st.t..K. `inputs` optionally replaces every x_t with a given (B, d) vector."""
        while st.t <= K:
            self.consume(st, rule, None if inputs is None else inputs[st.t - 1], record)
            if st.t == K:
                break
            self.advance(st, rule)
        return st

    def rollout(self, prompt_ids, prompt_mask, K, rule, inputs=None, record=False):
        """K consumed slots and K - 1 transitions. The state after slot K is never used."""
        return self.continue_slots(self.start(prompt_ids, prompt_mask), K, rule, inputs, record)

    # ----------------------------------------------------------------------------- after the last slot

    def suffix_nll(self, st, suffix_ids, suffix_mask, score_mask):
        """Teacher-forced -log p of the suffix tokens selected by score_mask.

        The suffix starts with <eot>, which is an input and never a target. Returns a flat vector over
        the scored tokens, ordered by row, and the row index of each entry.
        """
        _, h = self._append(st, self.backbone.embed(suffix_ids), suffix_mask)
        keep = score_mask[:, 1:].bool()
        logits = self.backbone.lm_head(h[:, :-1][keep])  # only scored positions, (M, V)
        return F.cross_entropy(logits, suffix_ids[:, 1:][keep], reduction="none"), keep.nonzero()[:, 0]

    @torch.no_grad()
    def generate(self, st, max_new_tokens, eos, pad):
        """Greedy decoding from <eot>. Returns (B, L) ids padded after EOS."""
        ids = self.backbone.marker_ids[1].expand(st.s.shape[0], 1)
        done = torch.zeros(st.s.shape[0], dtype=torch.bool, device=st.s.device)
        out = []
        for _ in range(max_new_tokens):
            _, h = self._append(st, self.backbone.embed(ids), torch.ones_like(ids))
            token = self.backbone.lm_head(h[:, -1]).argmax(-1).masked_fill(done, pad)
            out.append(token)
            done = done | (token == eos)
            if done.all():
                break
            ids = token[:, None]
        return torch.stack(out, dim=1)

    def forward(self, batch, K, rule):
        """Summed loss over supervised suffix tokens. The caller divides by the effective-batch count."""
        st = self.rollout(batch["prompt_ids"], batch["prompt_mask"], K, rule)
        nll, _ = self.suffix_nll(st, batch["suffix_ids"], batch["suffix_mask"], batch["loss_mask"])
        return nll.sum()
