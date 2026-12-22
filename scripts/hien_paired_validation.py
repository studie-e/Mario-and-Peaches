"""Sensitivity analysis only. Reuse trained policies, reset Torch per episode."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mario_ppo import evaluate

SEEDS = (711, 712, 713)
ARMS = ("fixed", "adaptive", "shuffled")


class PairedEnvironment:
    def __init__(self, env):
        self.env = env
        self.rows = []

    def reset(self, *, seed):
        initial = self.env.reset(seed=seed)
        torch.manual_seed(seed)
        self.rows.append({"seed": seed, "flag": False})
        return initial

    def step(self, action):
        result = self.env.step(action)
        self.rows[-1]["flag"] = bool(result[-1].get("flag_get", False))
        return result

    def close(self):
        self.env.close()


def validate(path, arm, seed):
    old = json.loads((path.parent.parent / "validation.json").read_text())
    ck = torch.load(path, weights_only=True, map_location="cpu")
    cfg = ck["config"]
    if (cfg["level"], cfg["seed"], ck["global_step"]) != ("4-2", seed, 512000):
        raise ValueError("Incorrect checkpoint")
    if (old["seed"], old["episodes"], old["global_step"]) != (8102, 20, 512000):
        raise ValueError("Incorrect validation")
    model, _ = evaluate.load_model(path)
    env = PairedEnvironment(evaluate.make_env("4-2", **dict(cfg["env"], eval_mode=True, record_frames=False)))
    with patch.object(evaluate, "make_env", return_value=env):
        new = evaluate.run_episodes(model, "4-2", cfg["env"], seed=8102, episodes=20, max_steps=3000)
    if old["noop_steps"] != new["noop_steps"] or any(old[k][0] != new[k][0] for k in ("steps", "x_pos")):
        raise ValueError("First episode or NOOP changed")
    if [r["seed"] for r in env.rows] != list(range(8102, 8122)):
        raise ValueError("Reset order changed")
    wins = sum(r["flag"] for r in env.rows)
    if wins / 20 != new["flag_rate"]:
        raise ValueError("Wrong win count")
    print("Verified", seed, arm, wins, flush=True)
    return {
        "train_seed": seed,
        "arm": arm,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "episodes": [dict(r, **{k: new[k][i] for k in ("steps", "x_pos", "noop_steps")})
                     for i, r in enumerate(env.rows)],
    }


def run(args):
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            path, = args.inputs.rglob(f"wave2/{seed}/{arm}/checkpoints/step_000512000.pt")
            rows.append(validate(path, arm, seed))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "paired_validation.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", default=Path("/kaggle/input"), type=Path)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args())
