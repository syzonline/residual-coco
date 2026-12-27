"""Paths, experiment configuration and JSON-lines files.

Every large asset lives under one workspace folder. Shared cluster folders are searched first and
are never written to by this project.
"""

import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("RC_WORKSPACE", ROOT / "workspace"))
RECORDS = WORKSPACE / "records"
RUNS = WORKSPACE / "runs"
RESULTS = Path(os.environ.get("RC_RESULTS", ROOT / "results"))

# kind -> (environment override, shared cluster root, workspace folder)
_ROOTS = {
    "codebases": ("RC_CODEBASES", "/yuntao229/CodeBases"),
    "models": ("RC_MODELS", "/yuntao229/Models"),
    "datasets": ("RC_DATASETS", "/yuntao229/Datasets"),
}


def search_roots(kind):
    """Folders to look in, in order: explicit override, shared cluster root, workspace."""
    env, shared = _ROOTS[kind]
    roots = [Path(os.environ[env])] if env in os.environ else []
    return roots + [Path(shared), WORKSPACE / kind]


def find_asset(kind, *names):
    """First existing path among root/name, or None."""
    for root in search_roots(kind):
        for name in names:
            if (root / name).exists():
                return root / name
    return None


def find_model(name):
    """Local folder of a Qwen checkpoint. Run scripts/prepare_models.sh if this fails."""
    path = find_asset("models", f"{name}/config.json", f"Qwen/{name}/config.json")
    if path is None:
        looked = ", ".join(str(r) for r in search_roots("models"))
        raise FileNotFoundError(f"{name} not found under {looked}. Run: bash scripts/prepare_models.sh {name}")
    return path.parent


def load_config(path):
    """Read a YAML config. `inherit: other.yaml` supplies defaults. The file stem names the experiment."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "inherit" in cfg:
        cfg = {**load_config(path.parent / cfg.pop("inherit")), **cfg}
    cfg["name"] = path.stem
    return cfg


def run_dir(cfg, arm, seed):
    """Folder of one trained model. The shared warm-up may belong to another experiment."""
    exp = cfg.get("warmup_from") or cfg["name"] if arm == "warmup" else cfg["name"]
    return RUNS / exp / arm / f"seed{seed}"


def arm_stages(cfg, arm):
    """Curriculum of one arm. `direct` removes the same text but never receives a latent slot."""
    if arm == "warmup":
        return [{"remove": 0, "latents": 0, "epochs": cfg["warmup_epochs"]}]
    if arm == "direct":
        return [{**stage, "latents": 0} for stage in cfg["stages"]]
    return cfg["stages"]


def trained_budget(cfg, arm):
    """Number of latent slots in the arm's final stage."""
    return arm_stages(cfg, arm)[-1]["latents"]


def write_rows(path, rows, **tags):
    """Written under a temporary name first, so an interrupted job leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.writelines(json.dumps({**tags, **row}) + "\n" for row in rows)
    tmp.rename(path)


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def covers(path, ids):
    """True if a rows file holds exactly these question ids. A missing or half-written file does not."""
    try:
        return {r["id"] for r in read_rows(path)} == set(ids)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def is_pruned(folder):
    """True if scripts/prune.py deleted this run's weights after checking its outputs."""
    return (folder / "pruned.json").exists()
