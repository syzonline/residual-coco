"""Build, save and load one trained model. Shared by train.py, evaluate.py and diagnostics.py."""

import json
import platform
from dataclasses import replace

import peft
import torch
import transformers

from backbone import load_backbone, load_tokenizer
from config import find_model, run_dir
from rollout import RULES, LatentReasoner

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def autocast(cfg):
    """BF16 autocast over FP32 weights. The residual stream, N(s) and the external sum stay in FP32."""
    return torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16")


def build_model(cfg, arm, seed):
    """Pretrained backbone with new markers. `seed` only affects LoRA and AGCLR gate initialization."""
    path = find_model(cfg["model"])
    tok = load_tokenizer(path)
    torch.manual_seed(seed)
    backbone = load_backbone(path, tok, cfg["tuning"], cfg["lora"])
    torch.manual_seed(seed)
    slot_rms = {"norm": None, "token": backbone.token_rms}[cfg["slot_input"]]
    return LatentReasoner(backbone, gated=arm == "agclr", slot_rms=slot_rms).to(DEVICE), tok


def save_weights(model, path):
    """Trainable parameters in FP32. Written to a temporary name first, so a killed job leaves no half file."""
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    unexpected = model.load_state_dict(state, strict=False).unexpected_keys
    if unexpected:
        raise RuntimeError(f"{path} does not match this model: {unexpected[:3]}")


def rule_for(cfg, arm, seed):
    """The arm's boundary rule. The fixed schedule comes from the magnitude arm of the same seed."""
    rule = RULES[arm]
    if arm == "fixed_magnitude":
        path = run_dir(cfg, "magnitude", seed) / "schedule.json"
        rule = replace(rule, schedule=tuple(json.loads(path.read_text())["median_a"]))
    return rule


def load_trained(cfg, arm, seed):
    """Selected checkpoint in eval mode."""
    model, tok = build_model(cfg, arm, seed)
    load_weights(model, run_dir(cfg, arm, seed) / "best.pt")
    return model.eval().requires_grad_(False), tok


def describe(cfg, model):
    """Facts recorded next to every run."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gain = model.backbone.final_norm.weight
    return {
        "config": cfg,
        "model_path": str(find_model(cfg["model"])),
        "trainable_parameters": trainable,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "gate_parameters": sum(p.numel() for p in model.gate.parameters()) if model.gate else 0,
        "final_gain_frozen": not gain.requires_grad,
        "slot_rms": model.slot_rms,
        "tied_embeddings": model.backbone.hf.config.tie_word_embeddings,
        "device": torch.cuda.get_device_name() if DEVICE == "cuda" else platform.processor() or "cpu",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
    }
