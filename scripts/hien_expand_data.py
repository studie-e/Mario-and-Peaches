"""Collect the proposed additional training episodes after the team locks its split."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from scripts.ppo_validation import seven_action_branches as ab
from scripts.ppo_validation.decision_metrics import validate


START = {"A11": 53000, "A33": 53016}
SEEDS = range(4701, 4711)
for name in START:
    ab.CHECKPOINTS[name] = (
        f"inputs/{name}.pt" if Path("inputs/encoder.pt").is_file()
        else f"results/ppo-team-20261220/4-2-A-s{name[1:]}/checkpoints/step_001003520.pt"
    )
if Path("inputs/encoder.pt").is_file():
    ab.PROTOCOL["search"]["source_checkpoint"] = "inputs/encoder.pt"


def plan(name):
    rows = []
    for seed in range(START[name], START[name] + 16):
        rng = np.random.default_rng([seed, 2])
        rows.append({"checkpoint": name, "prefix_seed": seed,
                     "marks": [rng.uniform(400, 1700), rng.uniform(1700, 2900)]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=START)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    specs = list(ab.sampled_specs(plan(args.name), "train"))
    from scripts.hien_wave2_package import INPUTS
    for key, path in ((args.name, ab.CHECKPOINTS[args.name]), ("encoder", ab.PROTOCOL["search"]["source_checkpoint"])):
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == INPUTS[key], path
    print(args.name, len(specs), "planned targets,", len(SEEDS), "continuation seeds")
    if not args.collect:
        return
    folder = args.out / args.name
    folder.mkdir(parents=True, exist_ok=False)
    ab.collect(specs, list(SEEDS), folder, 3000, 4, blind=True)
    states = ab.read_rows(folder / "states.csv")
    branches = ab.read_rows(folder / "branches.csv")
    groups, rejected = validate(branches, states)
    reached = {s["state_id"] for s in states if s["status"] == "ok"}
    assert len(states) == len(specs) and {s["state_id"] for s in specs} == {s["state_id"] for s in states}
    assert not rejected and set(groups) == reached and all(set(g) == set(SEEDS) for g in groups.values())
    assert len(branches) == len(reached) * len(SEEDS) * 7
    with np.load(folder / "features.npz", allow_pickle=False) as features:
        assert set(features["state_id"].tolist()) == reached
        assert features["features"].shape == (len(reached), 512) and np.isfinite(features["features"]).all()
    print("Verified", len(reached), "states,", len(branches), "branches")


if __name__ == "__main__":
    main()
