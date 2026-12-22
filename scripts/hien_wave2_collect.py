"""Wave 2 only. Never update Wave 1 labels, predictors, or held-out B33."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ppo_validation import seven_action_branches as ab

START = {"A11": 52000, "A33": 52012}


def plan(name):
    rows = []
    for seed in range(START[name], START[name] + 12):
        rng = np.random.default_rng([seed, 2])
        rows.append(
            {
                "checkpoint": name,
                "prefix_seed": seed,
                "marks": [rng.uniform(400, 1700), rng.uniform(1700, 2900)],
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=START)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folder = args.out / args.name
    folder.mkdir(exist_ok=False, parents=True)
    rows = plan(args.name)
    seeds = list(range(4601, 4611))
    (folder / "plan.json").write_text(json.dumps({"rows": rows, "continuation": seeds}, indent=2))
    specs = list(ab.sampled_specs(rows, "external"))
    ab.collect(specs, seeds, folder, 3000, 4, blind=True)
    states = ab.read_rows(folder / "states.csv")
    valid = {s["state_id"]: s["obs_hash"] for s in states if s["status"] == "ok"}
    needed = {(sid, seed, a) for sid in valid for seed in seeds for a in range(7)}
    for b in ab.read_rows(folder / "branches.csv"):
        if b["valid"] != "1" or b["obs_hash"] != valid[b["state_id"]]:
            raise ValueError("Invalid branch")
        needed.remove((b["state_id"], int(b["continuation_seed"]), int(b["action"])))
    if needed or len(states) != 24:
        raise ValueError("Incomplete branch data")
    print("Verified states", len(valid), flush=True)


# Spawned workers import this module afresh.
if __name__ in ("__main__", "__mp_main__"):
    ab.CHECKPOINTS.update({name: f"inputs/{name}.pt" for name in START})
    ab.PROTOCOL["search"]["source_checkpoint"] = "inputs/encoder.pt"

if __name__ == "__main__":
    main()
