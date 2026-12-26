"""Model-specific code: a causal LM split at the input of its final norm. Qwen2 by default, GPT-2 as a subclass.

In transformers 4.51.3, `Qwen2Model.forward` passes `inputs_embeds` unchanged into `layers[0]`, applies
`self.norm` after the last layer and exposes only the normalized result. The raw state z is therefore
read by a pre-hook on `model.norm`. RoPE enters inside attention, so nothing is added to the input. GPT-2 does
add something, a learned position embedding, so there the first block receives x_t + p_t.
"""

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MARKERS = ("<|start-latent|>", "<|end-latent|>", "<|latent|>")  # <bot>, <eot>, slot placeholder


class Backbone(nn.Module):
    def __init__(self, hf, marker_ids):
        super().__init__()
        self.hf = hf
        self.register_buffer("marker_ids", torch.tensor(marker_ids), persistent=False)
        self.marker_delta = None  # trainable marker rows, only in LoRA mode
        self.token_rms = None  # RMS of the pretrained token embeddings

    @property
    def core(self):
        return self.hf.model

    @property
    def final_norm(self):
        return self.core.norm

    def added(self, positions):
        """What the model adds to an input before its first block. It is not part of a slot's net update."""
        return 0.0

    def embed(self, ids):
        e = self.hf.get_input_embeddings()(ids)
        if self.marker_delta is not None:
            match = ids[..., None] == self.marker_ids  # (..., 3)
            e = e + self.marker_delta[match.int().argmax(-1)] * match.any(-1, keepdim=True)
        return e

    def norm(self, s):
        """Native final norm, in the backbone's input dtype. (..., d) -> (..., d)"""
        return self.final_norm(s.to(self.hf.get_input_embeddings().weight.dtype))

    def run(self, inputs, cache, mask, positions):
        """Run new positions on top of a cache.

        inputs (B, T, d) enters the first block as is. mask (B, past + T) is 1 on real tokens.
        positions (B, T) are RoPE indices. Returns z before the final norm, the native N(z), and the
        cache extended by T positions. The cache stays in the autograd graph.
        """
        raw = []
        hook = self.final_norm.register_forward_pre_hook(lambda module, args: raw.append(args[0]))
        try:
            out = self.core(
                inputs_embeds=inputs,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
            )
        finally:
            hook.remove()
        return raw[0], out.last_hidden_state, out.past_key_values

    def lm_head(self, h):
        """Logits in FP32 from the normalized output h."""
        return self.hf.lm_head(h).float()


class GPT2Backbone(Backbone):
    """GPT-2: a position embedding is added to every input, and the final norm is a LayerNorm with a bias."""

    @property
    def core(self):
        return self.hf.transformer

    @property
    def final_norm(self):
        return self.core.ln_f

    def added(self, positions):
        return self.core.wpe(positions)


def fork_cache(cache, detach=False):
    """A new cache over the same tensors. Updates concatenate, so branches never see each other."""
    new = DynamicCache()
    for layer, (k, v) in enumerate(cache):
        new.update(k.detach() if detach else k, v.detach() if detach else v, layer)
    return new


def load_tokenizer(path):
    """Base tokenizer plus three single-token markers. Existing tokens of the same name are kept."""
    tok = AutoTokenizer.from_pretrained(path)
    tok.add_tokens(list(MARKERS), special_tokens=True)
    if tok.pad_token is None:  # GPT-2. Padding is always masked, and decoding stops at the first EOS
        tok.pad_token = tok.eos_token
    return tok


def load_backbone(path, tok, tuning, lora):
    """FP32 weights with new marker rows. The rows depend only on the checkpoint, never on the arm."""
    hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="sdpa")
    for module in hf.modules():  # Qwen2 has no dropout. GPT-2's would make z - x_t - p_t inexact
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    marker_ids = [tok.convert_tokens_to_ids(m) for m in MARKERS]
    table = hf.get_input_embeddings().weight
    # Qwen2.5 pads its table beyond the tokenizer, so usually no resize happens. Never shrink it.
    if len(tok) > table.shape[0]:
        hf.resize_token_embeddings(len(tok))
        table = hf.get_input_embeddings().weight
    with torch.no_grad():
        known = table[: min(marker_ids)]
        token_rms = known.pow(2).mean().sqrt().item()
        noise = torch.randn(len(MARKERS), table.shape[1], generator=torch.Generator().manual_seed(2026))
        rows = known.mean(0) + known.std(0) * noise
        table[marker_ids] = rows
        if not hf.config.tie_word_embeddings:
            hf.lm_head.weight[marker_ids] = rows
    backbone = {"qwen2": Backbone, "gpt2": GPT2Backbone}[hf.config.model_type](hf, marker_ids)
    backbone.token_rms = token_rms

    if tuning == "lora":
        from peft import LoraConfig, inject_adapter_in_model

        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        inject_adapter_in_model(
            LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=0.0, target_modules=targets), hf
        )
        for name, p in hf.named_parameters():
            p.requires_grad = "lora_" in name
        backbone.marker_delta = nn.Parameter(torch.zeros(len(MARKERS), table.shape[1]))
    return backbone
