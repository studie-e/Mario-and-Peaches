"""Export only pre-action features for Linh, when Cúc has locked the new split."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path("results/ppo-adaptive/hien-v2")
FIELDS = ["state_id", "checkpoint", "prefix_seed", "episode", "obs_hash", "entropy"]


def states(folder):
    with (folder / "states.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def export(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    previous = states(ROOT / "expanded-development") + states(ROOT / "wave1/test")
    seen = {r["obs_hash"] for r in previous}
    ids = {r["state_id"] for r in previous}
    prefixes = {r["prefix_seed"] for r in previous}
    rows = [r for r in states(source) if r["status"] == "ok"]
    with np.load(source / "features.npz", allow_pickle=False) as f:
        keys, x = f["state_id"].tolist(), f["features"]
    if (not rows or len(rows) != len(keys) or len(set(keys)) != len(keys)
            or set(keys) != {r["state_id"] for r in rows}
            or x.shape != (len(keys), 512) or not np.isfinite(x).all()):
        raise ValueError("Feature/ID mismatch")
    lookup = dict(zip(keys, x))
    keep = []
    for r in sorted(rows, key=lambda row: row["state_id"]):
        if r["state_id"] in ids or r["prefix_seed"] in prefixes:
            raise ValueError("Reused episode or state")
        if not r["obs_hash"] or not np.isfinite(float(r["entropy"])):
            raise ValueError("Invalid pre-action data")
        if r["obs_hash"] not in seen:
            keep.append({k: r[k] for k in FIELDS})
            seen.add(r["obs_hash"])
    if not keep:
        raise ValueError("No independent observations")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "blind"
        out.mkdir()
        with (out / "states.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(keep)
        order = [r["state_id"] for r in keep]
        np.savez_compressed(out / "features.npz", state_id=order, features=np.stack([lookup[k] for k in order]))
        out.rename(dest)
    print("Exported", len(keep), "excluded duplicate observations", len(rows) - len(keep))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
