"""Join checked train/validation metrics with Hiền's CNN features by state_id.

Test labels and test features are handled separately after model freeze.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build(folders: list[Path], checked_metrics: Path, protocol_path: Path, out: Path) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    version = protocol["source_sha256"]
    checkpoints = protocol["checkpoint_sha256"]
    repo_root = protocol_path.resolve().parents[2]
    supplement = json.loads((repo_root / "results/ppo-validation/protocol_supplement.json").read_text(encoding="utf-8"))
    if supplement.get("version") != 2 or supplement.get("label", {}).get("primary") != "D >= 0.5":
        raise ValueError("Expected Cúc's locked V2 supplement with primary D label")
    checked = _rows(checked_metrics)
    if not checked or {row["split"] for row in checked} - {"train", "validation", "external"}:
        raise ValueError("Checked metrics may contain train, validation and external labels only; test stays blind")
    metrics = [row for row in checked if row["split"] in ("train", "validation")]
    if not metrics:
        raise ValueError("No train or validation states in checked metrics")
    metric_ids = [row["state_id"].strip() for row in metrics]
    if len(metric_ids) != len(set(metric_ids)):
        raise ValueError("Duplicate checked metric IDs")
    wanted = set(metric_ids)
    states: dict[str, dict[str, str]] = {}
    features: dict[str, np.ndarray] = {}
    for folder in folders:
        rows = _rows(folder / "states.csv")
        ids = [row["state_id"].strip() for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate state IDs in {folder}")
        with np.load(folder / "features.npz") as data:
            feature_ids = [str(value) for value in data["state_id"]]
            matrix = np.asarray(data["features"], dtype=np.float32)
        if (len(feature_ids) != len(set(feature_ids)) or set(feature_ids) != set(ids)
                or matrix.shape != (len(ids), 512) or not np.isfinite(matrix).all()):
            raise ValueError(f"Feature IDs, shape or values do not match states in {folder}")
        mapped = dict(zip(feature_ids, matrix))
        for row in rows:
            key = row["state_id"].strip()
            if key in states:
                raise ValueError(f"Duplicate state ID across handoffs: {key}; do not merge overlapping pilots")
            if key in wanted:
                states[key] = row
                features[key] = mapped[key]
    if set(states) != wanted:
        raise ValueError(f"Missing {len(wanted - set(states))} states selected by checked metrics")

    normalized = []
    group_splits: dict[tuple[str, str], str] = {}
    hash_splits: dict[str, str] = {}
    for metric in metrics:
        key = metric["state_id"].strip()
        row = states[key]
        checkpoint = row["checkpoint"]
        if checkpoint not in checkpoints or metric["checkpoint"] != checkpoint:
            raise ValueError(f"Checkpoint mismatch: {key}")
        split = metric["split"]
        seed = int(row["prefix_seed"])
        if ((split == "train" and not 50000 <= seed <= 50059)
                or (split == "validation" and not 60000 <= seed <= 60011)
                or row.get("status") != "ok"):
            raise ValueError(f"State outside V2 collection plan: {key}")
        episode = f"{row['prefix_seed']}:{row['episode']}"
        group = (checkpoints[checkpoint], episode)
        obs_hash = row["obs_hash"].strip()
        if not obs_hash or group_splits.setdefault(group, split) != split or hash_splits.setdefault(obs_hash, split) != split:
            raise ValueError(f"Episode or observation leaks across train/validation: {key}")
        normalized.append({"state_id": key, "checkpoint": checkpoint,
                           "prefix_seed": row["prefix_seed"], "episode": row["episode"],
                           "obs_hash": obs_hash, "split": split, "entropy": row["entropy"],
                           "origin_episode": episode, "checkpoint_sha256": checkpoints[checkpoint],
                           "feature_version": version})

    out.mkdir(parents=True, exist_ok=True)
    fields = list(normalized[0])
    with (out / "states.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(normalized)
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    np.savez_compressed(out / "features.npz", state_id=metric_ids,
                        features=np.stack([features[key] for key in metric_ids]))
    report = {"states": len(metrics), "splits": {split: sum(row["split"] == split for row in metrics)
                                               for split in ("train", "validation")},
              "feature_version": version, "source_folders": [folder.resolve().relative_to(repo_root).as_posix()
                                                              for folder in folders],
              "labels": "D >= 0.5", "test_labels_read": False}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--checked-metrics", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.checked_metrics, args.protocol, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
