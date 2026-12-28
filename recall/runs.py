"""Build, save, load and name one trained model of the restricted-recall study."""

import hashlib
import json

import torch

from checkpoints import DEVICE, build_model, describe, load_weights
from config import RESULTS, RUNS, load_config
from recall.model import Method, RecallModel

# Settings that decide what a run learns. A finished run is only reused if they are unchanged. The precision follows the GPU and
# is recorded with each run, so all arms of one seed have to be trained on the same kind of GPU.
TRAINING = ("model", "tuning", "task", "train_subset", "epochs", "batch_size", "lr", "warmup_frac", "weight_decay", "grad_clip",
            "budgets", "step_decay_gamma", "slot_input", "visible_slots", "start")


def load(path):
    """The config with `precision: auto` resolved: BF16 autocast where the GPU has it, FP32 elsewhere."""
    cfg = load_config(path)
    if cfg["precision"] == "auto":
        native = DEVICE == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        cfg["precision"] = "bf16" if native else "fp32"
    return cfg


def study(cfg):
    return cfg["name"].removeprefix("recall_")


def folder(cfg, access, arm, seed):
    """Access is part of the path, so a checkpoint is never read under another access condition by accident."""
    return RUNS / "recall" / study(cfg) / access / arm / f"seed{seed}"


def start_folder(seed):
    """The warm-up that all arms of a seed share, see recall/warmup.py."""
    return RUNS / "recall" / "start" / f"seed{seed}"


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
    extra = {"gist": max(cfg["budgets"]), "rmt": max(cfg["budgets"]) - 1}.get(method.arm, 0)
    return RecallModel(core, extra).to(DEVICE), tok


def settings(cfg, method):
    return {k: cfg.get(k) for k in TRAINING} | {"access": method.access, "arm": method.arm}


def check_same(cfg, method, path):
    """Stop if the run saved here was trained with other settings than the config now asks for."""
    if (path / "run.json").exists():
        saved, wanted = json.loads((path / "run.json").read_text())["settings"], settings(cfg, method)
        changed = {k: {"saved": saved.get(k), "config": wanted[k]} for k in wanted if saved.get(k) != wanted[k]}
        if changed:
            raise SystemExit(f"{path} was trained with other settings: {changed}. Use a new config name.")


def check_start(cfg, seed):
    """Stop if the shared start of this seed is missing or was trained with other settings."""
    path = start_folder(seed)
    if not (path / "start.pt").exists():
        raise SystemExit(f"{path}/start.pt does not exist. Run: python -m recall.warmup --config configs/recall_{study(cfg)}.yaml --seed {seed}")
    saved = json.loads((path / "run.json").read_text())["settings"]
    changed = {k: {"saved": saved[k], "config": cfg[k]} for k in ("model", "tuning", "weight_decay", "warmup_frac", "grad_clip", "start") if saved[k] != cfg[k]}
    if changed:
        raise SystemExit(f"{path} was trained with other settings: {changed}")


def load_start(cfg, model, seed):
    """Continue from the shared warm-up if the config has one. Returns the SHA-256 of its file. Learned write positions stay as they are."""
    if not cfg.get("start"):
        return None
    check_start(cfg, seed)
    path = start_folder(seed) / "start.pt"
    load_weights(model, path)
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def facts(cfg, method, seed, model):
    about = describe(cfg, model.core)
    learned = 0 if model.extra is None else model.extra.numel()
    return {"settings": settings(cfg, method), "seed": seed, "learned_write_positions": learned} | about


def load_trained(cfg, access, arm, seed):
    method = method_of(cfg, access, arm)
    path = folder(cfg, access, arm, seed)
    if not (path / "selection.json").exists():
        raise SystemExit(f"{path} is not finished")
    check_same(cfg, method, path)
    model, tok = build(cfg, method, seed)
    load_weights(model, path / "best.pt")
    return model.eval().requires_grad_(False), tok, method


def save(path, state):
    """Written under a temporary name first, so a killed job leaves no half file."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)
