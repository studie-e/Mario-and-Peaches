"""Train Linh's outside-list bonus level 7-1, transfer from the team's 1-1 model."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


COMMIT = "f16a43bb3c1891e78bd150c6cbe0e4916e125aa0"
LEVEL = "7-1"
TOTAL_STEPS = 10_000_000
STOP_AT_STEPS = 3_002_368  # 16 envs * 256 steps; leaves time for evaluation/upload.
REPO = Path("/tmp/mario-ppo-linh-7-1")
RUN = Path("/kaggle/working/linh-7-1-transfer-seed2-10m-part1")
RESUME = REPO / "best_models/1-1/xuat-phat-1-1.pt"
RESULT = Path("/kaggle/working/linh-7-1-transfer-seed2-part1-evaluation-20.json")
VIDEO = Path("/kaggle/working/linh-7-1-transfer-seed2-part1-evaluation-20.mp4")


def run(command, **kwargs):
    print("command:", command, flush=True)
    subprocess.run(command, check=True, **kwargs)


print("cpu_count:", os.cpu_count(), flush=True)
print("python:", sys.version.split()[0], flush=True)
print("commit:", COMMIT, flush=True)

run(["git", "init", "--quiet", str(REPO)])
run(["git", "-C", str(REPO), "remote", "add", "origin", "https://github.com/studie-e/Mario-and-Peaches.git"])
run(["git", "-C", str(REPO), "config", "extensions.partialClone", "origin"])
run(["git", "-C", str(REPO), "config", "remote.origin.promisor", "true"])
run(["git", "-C", str(REPO), "config", "remote.origin.partialCloneFilter", "blob:none"])
run(["git", "-C", str(REPO), "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", COMMIT])
run(["git", "-C", str(REPO), "sparse-checkout", "init", "--cone"])
run(["git", "-C", str(REPO), "sparse-checkout", "set", "mario_ppo", "configs", "scripts", "tests", "best_models/1-1"])
run(["git", "-C", str(REPO), "checkout", "--quiet", "FETCH_HEAD"])

# The transfer checkpoint resets optimizer/global_step; this patch only limits
# the current Kaggle session while preserving the full 10M LR schedule.
train_file = REPO / "mario_ppo/train.py"
source = train_file.read_text(encoding="utf-8")
needle = "        while global_step < a.total_steps:\n"
replacement = (
    "        stop_at_steps = int(a.get('stop_at_steps', a.total_steps))\n"
    "        while global_step < stop_at_steps:\n"
)
if source.count(needle) != 1:
    raise RuntimeError("Could not install stop_at_steps support in train.py")
train_file.write_text(source.replace(needle, replacement), encoding="utf-8")

run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "numpy<2"])
run([sys.executable, "-m", "pytest", "-q"], cwd=REPO)

command = [
    sys.executable, "-m", "mario_ppo.train",
    f"level={LEVEL}", "device=cpu", "seed=2", "algo.gamma=0.99",
    "algo.num_envs=16", "torch_threads=2", "algo.num_steps=256",
    f"algo.total_steps={TOTAL_STEPS}", f"algo.stop_at_steps={STOP_AT_STEPS}",
    "checkpoint_every=500000", "eval_episodes=5", "eval_max_steps=3000", "video=true",
    f"resume={RESUME}", f"run_dir={RUN}",
]
started = time.perf_counter()
run(command, cwd=REPO)

checkpoints = sorted((RUN / "checkpoints").glob("step_*.pt"))
if not checkpoints or checkpoints[-1].stem != f"step_{STOP_AT_STEPS:09d}":
    raise RuntimeError("Final checkpoint is missing or has the wrong step")
final_checkpoint = checkpoints[-1]
run([
    sys.executable, "-m", "mario_ppo.evaluate",
    "--ckpt", str(final_checkpoint), "--level", LEVEL,
    "--episodes", "20", "--seed", "2026", "--out", str(RESULT), "--video", str(VIDEO),
], cwd=REPO)

with (RUN / "progress.csv").open(newline="") as handle:
    last = list(csv.DictReader(handle))[-1]
evaluation = json.loads(RESULT.read_text(encoding="utf-8"))
summary = {
    "commit": COMMIT,
    "level": LEVEL,
    "source_checkpoint": str(RESUME.relative_to(REPO)),
    "seed": 2,
    "gamma": 0.99,
    "num_envs": 16,
    "torch_threads": 2,
    "total_schedule_steps": TOTAL_STEPS,
    "part_stop_at_steps": STOP_AT_STEPS,
    "global_step": int(last["global_step"]),
    "sps": float(last["sps"]),
    "training_x_pos": float(last["x_pos"]),
    "training_flag_rate": float(last["flag_rate"]),
    "evaluation_20_flag_rate": float(evaluation["flag_rate"]),
    "final_checkpoint": str(final_checkpoint),
    "wall_seconds": round(time.perf_counter() - started, 1),
    "run_dir": str(RUN),
}
(Path("/kaggle/working") / "linh-7-1-transfer-seed2-part1-summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print("LINH_7_1_TRANSFER_PART1_COMPLETE", json.dumps(summary), flush=True)
