"""Build, save, load and name one trained model of the restricted-recall study."""

import hashlib
import json
import os
from pathlib import Path

import torch

from checkpoints import DEVICE, build_model, describe, load_weights
from config import RESULTS, RUNS, load_config
from recall.model import Method, RecallModel

# Settings that decide what a run learns. A finished run is only reused if they are unchanged. The precision follows the GPU and
# is recorded with each run, so all arms of one seed have to be trained on the same kind of GPU, or the seed belongs in `fp32_seeds`.
TRAINING = ("model", "tuning", "task", "train_split", "train_subset", "epochs", "batch_size", "lr", "warmup_frac", "weight_decay", "grad_clip",
            "budgets", "step_decay_gamma", "slot_input", "visible_slots", "start", "activation")


def load(path, seed=None):
    """The config with `precision: auto` resolved: BF16 autocast where the GPU has it, FP32 elsewhere and for `fp32_seeds`."""
    cfg = load_config(path)
    if cfg["precision"] == "auto":
        native = DEVICE == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        cfg["precision"] = "bf16" if native and seed not in cfg.get("fp32_seeds", ()) else "fp32"
    return cfg


def set_products(cfg):
    """TF32, a faster FP32 product with fewer digits, for BF16 runs only. There the gate has the only FP32 products. An FP32 run stays in FP32 on
    every GPU. Training and scoring both call this, so a run is scored with the products it was trained with."""
    torch.backends.cuda.matmul.allow_tf32 = cfg["precision"] == "bf16"


def study(cfg):
    return cfg["name"].removeprefix("recall_")


def folder(cfg, access, arm, seed):
    """Access is part of the path, so a checkpoint is never read under another access condition by accident."""
    return RUNS / "recall" / study(cfg) / access / arm / f"seed{seed}"


def resume_files(out):
    """Where the state of an unfinished run may be, the place for new ones last. It is three times as large as the weights and exists twice while it
    is saved, so RC_SCRATCH can name a folder on another disk."""
    scratch = os.environ.get("RC_SCRATCH")
    return [out / "resume.pt"] + ([Path(scratch) / out.relative_to(RUNS) / "resume.pt"] if scratch else [])


def start_folder(seed, arm=None):
    """The warm-up that all arms of a seed share, see recall/warmup.py. With `arm`, the one that only this arm continues from."""
    return RUNS / "recall" / (f"start_own/{arm}" if arm else "start") / f"seed{seed}"


def report_dir(cfg, split):
    return RESULTS / "recall" / study(cfg) / split


def cells(cfg):
    """(access, arm) pairs of a study, in the order of its config."""
    return [(access, arm) for access, arms in cfg["arms"].items() for arm in arms]


def method_of(cfg, access, arm):
    return Method(arm, access, cfg["step_decay_gamma"])


def budgets_of(cfg, method, extrapolate=False):
    """Slot budgets to evaluate. Without slots, or for Identity, every budget is the same model, so one is enough."""
    if not method.slots:
        return [cfg["primary_budget"]]
    learned = method.arm in ("gist", "rmt")  # their write positions beyond the trained budgets do not exist
    return cfg["budgets"] + (cfg["extrapolated"] if extrapolate and not learned else [])


def build(cfg, method, seed):
    """The pretrained checkpoint with new marker rows, the same for every arm."""
    core, tok = build_model(cfg, method.arm, seed)
    most = max(cfg["budgets"] or [1])
    extra = {"gist": most, "rmt": most - 1}.get(method.arm, 0)
    return RecallModel(core, extra, gated=method.arm == "gated_blend").to(DEVICE), tok


def settings(cfg, method):
    return {k: cfg.get(k) for k in TRAINING} | {"access": method.access, "arm": method.arm}


def check_same(cfg, method, path):
    """Stop if the run saved here was trained with other settings than the config now asks for."""
    if (path / "run.json").exists():
        saved, wanted = json.loads((path / "run.json").read_text())["settings"], settings(cfg, method)
        changed = {k: {"saved": saved.get(k), "config": wanted[k]} for k in wanted if saved.get(k) != wanted[k]}
        if changed:
            raise SystemExit(f"{path} was trained with other settings: {changed}. Use a new config name.")


def check_start(cfg, seed, arm):
    """The folder of the warm-up that this arm continues from. Stops if it is missing or was trained with other settings."""
    own = cfg["start"].get("own")
    path = start_folder(seed, arm if own else None)
    if not (path / "start.pt").exists():
        command = f"python -m recall.warmup --config configs/recall_{study(cfg)}.yaml --seed {seed}" + (f" --arm {arm}" if own else "")
        raise SystemExit(f"{path}/start.pt does not exist. Run: {command}")
    saved = json.loads((path / "run.json").read_text())["settings"]
    names = ("model", "tuning", "weight_decay", "warmup_frac", "grad_clip", "start") + (("budgets", "step_decay_gamma") if own else ())
    changed = {k: {"saved": saved[k], "config": cfg[k]} for k in names if saved[k] != cfg[k]}
    if changed:
        raise SystemExit(f"{path} was trained with other settings: {changed}")
    return path


def load_start(cfg, model, seed, arm):
    """Continue from a warm-up if the config has one. Returns the SHA-256 of its file. Learned write positions stay as they are."""
    if not cfg.get("start"):
        return None
    path = check_start(cfg, seed, arm) / "start.pt"
    load_weights(model, path)
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def facts(cfg, method, seed, model):
    about = describe(cfg, model.core)
    learned = 0 if model.extra is None else model.extra.numel()
    gate = 0 if model.gate is None else sum(p.numel() for p in model.gate.parameters())
    return {"settings": settings(cfg, method), "seed": seed, "learned_write_positions": learned, "blend_gate_parameters": gate} | about


def load_trained(cfg, access, arm, seed):
    """The chosen epoch of a finished run. A run trained in FP32 is also scored in FP32, which this sets in `cfg`."""
    method = method_of(cfg, access, arm)
    path = folder(cfg, access, arm, seed)
    if not (path / "selection.json").exists():
        raise SystemExit(f"{path} is not finished")
    check_same(cfg, method, path)
    if json.loads((path / "run.json").read_text())["config"]["precision"] == "fp32":
        cfg["precision"] = "fp32"
    set_products(cfg)
    model, tok = build(cfg, method, seed)
    load_weights(model, path / "best.pt", complete=True)
    return model.eval().requires_grad_(False), tok, method


def save(path, state):
    """Written under a temporary name first, so a killed job leaves no half file."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)
