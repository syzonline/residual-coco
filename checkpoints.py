"""Build, save and load one trained model. Shared by train.py, evaluate.py and diagnostics.py."""

import json
import os
import platform
import subprocess
from dataclasses import replace

import torch
import transformers

from backbone import load_backbone, load_tokenizer
from config import ROOT, arm_stages, find_model, run_dir
from rollout import RULES, LatentReasoner

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def autocast(cfg):
    """BF16 autocast over FP32 weights. The residual stream, N(s) and the external sum stay in FP32."""
    return torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16")


def build_model(cfg, arm, seed):
    """Pretrained backbone with new markers. `seed` only affects the AGCLR gate initialization."""
    path = find_model(cfg["model"])
    tok = load_tokenizer(path)
    backbone = load_backbone(path, tok, cfg.get("activation"))
    torch.manual_seed(seed)
    slot_rms = {"norm": None, "token": backbone.token_rms}[cfg["slot_input"]]
    newest_only = {"all": False, "newest": True}[cfg["visible_slots"]]
    return LatentReasoner(backbone, gated=arm == "agclr", slot_rms=slot_rms, newest_only=newest_only).to(DEVICE), tok


def save_weights(model, path):
    """Trainable parameters in FP32. Written to a temporary name first, so a killed job leaves no half file."""
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)


def retire(path):
    """Weights that the run itself no longer needs: deleted, or kept under extra/ if RC_KEEP_CHECKPOINTS is set."""
    if os.environ.get("RC_KEEP_CHECKPOINTS") and path.exists():
        (path.parent / "extra").mkdir(exist_ok=True)
        path.rename(path.parent / "extra" / path.name)
    path.unlink(missing_ok=True)


def load_weights(model, path, complete=False):
    """`complete`: the file must hold every trainable parameter. Without it, parts that a warm-up does not have keep their first values."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    wrong = model.load_state_dict(state, strict=False).unexpected_keys
    if complete:
        wrong += [n for n, p in model.named_parameters() if p.requires_grad and n not in state]
    if wrong:
        raise RuntimeError(f"{path} does not match this model: {wrong[:3]}")


def rule_for(cfg, arm, seed):
    """The arm's boundary rule. The fixed schedule comes from the magnitude arm of the same seed."""
    rule = RULES[arm]
    if arm == "fixed_magnitude":
        path = run_dir(cfg, "magnitude", seed) / "schedule.json"
        rule = replace(rule, schedule=tuple(json.loads(path.read_text())["median_a"]))
    if arm == "residual_step_decay":
        gamma = cfg.get("step_decay_gamma")
        if gamma is None or not 0 <= gamma <= 1:
            raise ValueError(f"{arm} needs step_decay_gamma between 0 and 1 in the config, got {gamma}")
        rule = replace(rule, gamma=float(gamma))
    return rule


def training_settings(cfg, arm):
    """Every setting that decides what a run learns. The micro-batch only changes rounding, so it is left out."""
    cfg = {"lr_decay": "cosine", "slot_input": "norm", "visible_slots": "all"} | cfg  # runs older than these options
    names = ["model", "tuning", "precision", "batch_size", "weight_decay", "warmup_frac", "lr_decay", "grad_clip"]
    out = {k: cfg[k] for k in [*names, "dataset", "train_subset"]}
    out |= {"lr": cfg["lr"][cfg["tuning"]], "curriculum": arm_stages(cfg, arm)}
    if arm != "warmup":
        out |= {k: cfg[k] for k in ("slot_input", "visible_slots")} | {"warmup_from": cfg.get("warmup_from") or cfg["name"]}
    if arm == "residual_step_decay":
        out["step_decay_gamma"] = cfg.get("step_decay_gamma")
    return out


def check_same_training(cfg, arm, seed):
    """Stop if the run saved under this name was trained with other settings than the config now asks for."""
    path = run_dir(cfg, arm, seed) / "run.json"
    if path.exists():
        saved, wanted = training_settings(json.loads(path.read_text())["config"], arm), training_settings(cfg, arm)
        changed = {k: {"saved": saved[k], "config": wanted[k]} for k in wanted if saved[k] != wanted[k]}
        if changed:
            raise SystemExit(f"{path.parent} was trained with other settings: {changed}. Use a new config name.")


def load_trained(cfg, arm, seed):
    """Selected checkpoint in eval mode."""
    check_same_training(cfg, arm, seed)
    model, tok = build_model(cfg, arm, seed)
    load_weights(model, run_dir(cfg, arm, seed) / "best.pt")
    return model.eval().requires_grad_(False), tok


def commit():
    """Revision of the code, with a mark if tracked files were edited. None outside a git checkout."""
    git = ["git", "-C", str(ROOT), "describe", "--always", "--abbrev=40", "--dirty", "--exclude=*"]
    done = subprocess.run(git, capture_output=True, text=True)
    return done.stdout.strip() or None


def describe(cfg, model):
    """Facts recorded next to every run."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gain = model.backbone.final_norm.weight
    return {
        "config": cfg,
        "commit": commit(),
        "gpu_slots": os.environ.get("GPUS"),  # "0,0" means that two jobs shared GPU 0
        "mps": "CUDA_MPS_PIPE_DIRECTORY" in os.environ,  # with NVIDIA MPS their kernels overlap instead of taking turns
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
        },
    }
