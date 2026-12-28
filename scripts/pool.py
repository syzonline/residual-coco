"""Run shell commands from stdin, one per GPU at a time, in the listed order.

    printf '%s\n' "cmd a" "cmd b" | python scripts/pool.py

GPUs come from $GPUS ("0,1,2"), then CUDA_VISIBLE_DEVICES, then nvidia-smi. Logs go to workspace/logs/.
A failed command does not stop the others. The exit code is 1 if any command failed.
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import WORKSPACE

listed = os.environ.get("GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
if not listed:
    listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    listed = ",".join(str(i) for i in range(len(listing.strip().splitlines())))
gpus = Queue()
for gpu in listed.split(","):
    gpus.put(gpu)
logs = WORKSPACE / "logs"
logs.mkdir(parents=True, exist_ok=True)


def run(command):
    gpu = gpus.get()
    # The log name comes from the first program of the line, for example train_gsm_main_residual_17.log.
    names = r"-m [\w.]*\b(\w+)|(\w+)\.py|configs/(\w+)\.yaml|--access (\w+)|--arm (\w+)|--seed (\d+)"
    parts = re.findall(names, command.split("&&")[0])
    log = logs / ("_".join("".join(p) for p in parts) + ".log")
    print(f"[gpu {gpu}] start  {command}\n         log    {log}", flush=True)
    with open(log, "a") as f:
        code = subprocess.run(["bash", "-c", command], stdout=f, stderr=subprocess.STDOUT,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}).returncode
    gpus.put(gpu)
    print(f"[gpu {gpu}] {'done ' if code == 0 else 'FAILED'}  {command}", flush=True)
    return code


commands = [line.strip() for line in sys.stdin if line.strip()]
with ThreadPoolExecutor(gpus.qsize()) as pool:
    codes = list(pool.map(run, commands))
failed = [c for c, code in zip(commands, codes) if code]
if failed:
    sys.exit("failed:\n" + "\n".join(failed))
