"""Tests run on the CPU in a throwaway workspace, so they never touch the GPU, real runs or real results."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

FOLDER = Path(tempfile.mkdtemp(prefix="residual_coco_tests_"))
os.environ |= {  # read when config.py and torch are first imported, which happens after this file
    "CUDA_VISIBLE_DEVICES": "", "RC_WORKSPACE": str(FOLDER), "RC_MODELS": str(FOLDER / "models"), "RC_RESULTS": str(FOLDER / "results"),
}
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

torch.set_num_threads(4)  # the models are tiny, and more threads only slow them down


@pytest.fixture(scope="session", autouse=True)
def remove_workspace():
    yield
    shutil.rmtree(FOLDER, ignore_errors=True)
