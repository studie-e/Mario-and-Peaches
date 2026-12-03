"""Linh 1-1 run, pinned to v1-code and the group's 16/2 configuration."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


COMMIT = "7eae99f"
REPO = Path("/tmp/mario-ppo-linh-3m")
RUN = Path("/kaggle/working/linh-1-1-gamma09-seed2-3m-16env")
COMMAND = [
    sys.executable, "-m", "mario_ppo.train",
    "level=1-1", "device=cpu", "seed=2", "algo.gamma=0.9",
    "algo.num_envs=16", "torch_threads=2", "algo.num_steps=256",
    "algo.total_steps=3000000", "checkpoint_every=500000",
    "eval_episodes=5", "video=true", f"run_dir={RUN}",
]

print("cpu_count:", os.cpu_count(), flush=True)
print("python:", sys.version.split()[0], flush=True)
print("commit:", COMMIT, flush=True)
print("command:", COMMAND, flush=True)
subprocess.run(
    ["git", "clone", "--quiet", "https://github.com/studie-e/Mario-and-Peaches.git", str(REPO)],
    check=True,
)
subprocess.run(["git", "-C", str(REPO), "checkout", "--quiet", COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "numpy<2"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO, check=True)

started = time.perf_counter()
subprocess.run(COMMAND, cwd=REPO, check=True)
with (RUN / "progress.csv").open(newline="") as handle:
    last = list(csv.DictReader(handle))[-1]
summary = {
    "commit": COMMIT,
    "level": "1-1",
    "gamma": 0.9,
    "seed": 2,
    "num_envs": 16,
    "torch_threads": 2,
    "total_steps": 3000000,
    "global_step": int(last["global_step"]),
    "sps": float(last["sps"]),
    "wall_seconds": round(time.perf_counter() - started, 1),
    "run_dir": str(RUN),
}
(Path("/kaggle/working") / "linh-train-16env-summary.json").write_text(json.dumps(summary, indent=2))
print("LINH_TRAIN_COMPLETE", json.dumps(summary), flush=True)
