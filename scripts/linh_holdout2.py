"""Finish Linh's locked old-vs-expanded comparison when Hien's new runs arrive.

The fit command uses Wave 1 train, A11/A33 Wave 2 development, and the
additional A11/A33 runs with prefix seeds 53000-53031. Predict reads only
Cuc's exported states and features, then writes the required long CSV and
training provenance manifest before any holdout labels are opened.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from scripts.linh_data_comparison import (CHECKPOINT_SHA256, ENCODER_SHA256,
                                          OLD_TEST_STATES, PREPARED, ROOT, ZIP,
                                          file_rows, load_dataset,
                                          load_development, new_mlp, rows, sha256)
from scripts.ppo_validation.decision_metrics import validate


BASELINE = ROOT / "results/ppo-adaptive/hien-v2/wave2/linh-comparison/old.joblib"
PROTOCOL = ROOT / "results/ppo-validation/holdout2/protocol.json"
EPISODES = ROOT / "results/ppo-validation/holdout2/episodes.csv"


def plan():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["name"] != "holdout2" or protocol["encoder_sha256"] != ENCODER_SHA256:
        raise ValueError("Unexpected holdout2 protocol")
    if sha256(EPISODES.read_bytes().replace(b"\r\n", b"\n")) != protocol["episodes_sha256_lf"]:
        raise ValueError("Locked holdout2 episodes changed")
    return protocol


def load_additional(folders: list[Path], known_ids: set[str], known_hashes: set[str]):
    if len(folders) != 2:
        raise ValueError("Require separate A11 and A33 additional-data folders")
    all_ids, all_features, all_labels = [], [], []
    by_checkpoint = {}
    for index, folder in enumerate(folders):
        states = file_rows(folder / "states.csv")
        branches = file_rows(folder / "branches.csv")
        metrics = file_rows(folder / "metrics.csv")
        if not states or not branches:
            raise ValueError(f"Empty additional data: {folder}")
        checkpoints = {row["checkpoint"] for row in states}
        if len(checkpoints) != 1:
            raise ValueError(f"Mixed checkpoints: {folder}")
        checkpoint = checkpoints.pop()
        if checkpoint not in CHECKPOINT_SHA256 or checkpoint in by_checkpoint:
            raise ValueError(f"Expected one A11 and one A33 folder, got {checkpoint}")
        if checkpoint != ("A11", "A33")[index]:
            raise ValueError("Pass additional folders in A11, A33 order")
        valid_states = [row for row in states if row["status"] == "ok"]
        if len({row["state_id"] for row in states}) != len(states):
            raise ValueError(f"Duplicate additional state IDs: {folder}")
        expected_seeds = set(range(53000, 53016)) if checkpoint == "A11" else set(range(53016, 53032))
        actual_seeds = {int(row["prefix_seed"]) for row in states}
        if actual_seeds != expected_seeds or len(valid_states) != 32 or len(states) != 32:
            raise ValueError(f"Missing planned additional episodes/states: {folder}")
        if any(sum(int(row["prefix_seed"]) == seed for row in valid_states) != 2
               for seed in expected_seeds):
            raise ValueError(f"Expected two reached states per additional episode: {folder}")
        if (len(metrics) != len(valid_states) or len({row["state_id"] for row in metrics}) != len(metrics)
                or {row["state_id"] for row in metrics} != {row["state_id"] for row in valid_states}):
            raise ValueError(f"Additional metrics do not match states: {folder}")
        metrics_by_id = {row["state_id"]: row for row in metrics}
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            feature_ids = [str(value) for value in data["state_id"]]
            matrix = np.asarray(data["features"], dtype=np.float32)
        if (len(feature_ids) != len(set(feature_ids)) or
                set(feature_ids) != {row["state_id"] for row in valid_states} or
                matrix.shape != (len(feature_ids), 512) or not np.isfinite(matrix).all()):
            raise ValueError(f"Invalid additional features: {folder}")
        features = dict(zip(feature_ids, matrix))
        groups, rejected = validate(branches, states)
        if rejected or set(groups) != set(feature_ids):
            raise ValueError(f"Incomplete or rejected additional branches: {folder}")
        positives = 0
        for state in valid_states:
            key = state["state_id"]
            seed = int(state["prefix_seed"])
            allowed = range(53000, 53016) if checkpoint == "A11" else range(53016, 53032)
            if seed not in allowed or state["split"] != "train":
                raise ValueError(f"State outside locked train plan: {key}")
            if not key.startswith(f"{checkpoint}-{seed}-") or state["episode"] != f"{checkpoint}-{seed}":
                raise ValueError(f"State/episode ID mismatch: {key}")
            image_hash = state["obs_hash"]
            if key in known_ids or not image_hash or image_hash in known_hashes:
                raise ValueError(f"State/observation overlap: {key}")
            if not np.isfinite(float(state["entropy"])):
                raise ValueError(f"Invalid entropy: {key}")
            probabilities = np.asarray([float(state[f"p{action}"]) for action in range(7)])
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or not np.isclose(probabilities.sum(), 1, atol=1e-5)):
                raise ValueError(f"Invalid policy probabilities: {key}")
            sets = groups[key]
            if set(sets) != set(range(4701, 4711)):
                raise ValueError(f"Missing continuation seeds: {key}")
            outcomes = np.asarray([sets[s] for s in sorted(sets)], dtype=np.float64)
            d = float(np.ptp(outcomes.mean(axis=0)))
            metric = metrics_by_id[key]
            if (metric["checkpoint"] != checkpoint or metric["episode"] != state["episode"]
                    or int(metric["sets"]) != 10 or not np.isclose(float(metric["D"]), d)):
                raise ValueError(f"Additional metrics disagree with branches: {key}")
            label = int(d >= 0.5 - 1e-9)
            all_ids.append(key)
            all_features.append(features[key])
            all_labels.append(label)
            positives += label
            known_ids.add(key)
            known_hashes.add(image_hash)
        by_checkpoint[checkpoint] = {"states": len(valid_states), "positives": positives,
                                     "episodes": len({s["prefix_seed"] for s in valid_states})}
    if set(by_checkpoint) != set(CHECKPOINT_SHA256) or not all_ids:
        raise ValueError("A11/A33 additional training data incomplete")
    return all_ids, np.stack(all_features), np.asarray(all_labels, dtype=np.int8), by_checkpoint


def fit(folders: list[Path], out: Path):
    protocol = plan()
    if out.exists():
        raise FileExistsError(out)
    old_states, x, _, y, _, version = load_dataset(
        PREPARED / "states.csv", PREPARED / "features.npz", PREPARED / "metrics.csv", 0.5)
    if version != ENCODER_SHA256:
        raise ValueError("Wave 1 encoder changed")
    train = np.asarray([row["split"] == "train" for row in old_states])
    old_ids = [row["state_id"] for row, selected in zip(old_states, train) if selected]
    selection_ids = [row["state_id"] for row, selected in zip(old_states, train) if not selected]
    if len(old_ids) != 116 or len(selection_ids) != 22:
        raise ValueError("Wave 1 split changed")
    dev_ids, dev_x, dev_y, _, dev_counts = load_development(old_states)
    known_ids = {row["state_id"] for row in old_states + file_rows(OLD_TEST_STATES)} | set(dev_ids)
    known_hashes = {row["obs_hash"] for row in old_states + file_rows(OLD_TEST_STATES) if row.get("obs_hash")}
    with __import__("zipfile").ZipFile(ZIP) as archive:
        known_hashes |= {row["obs_hash"] for name in CHECKPOINT_SHA256
                         for row in rows(archive.read(f"{name}/states.csv")) if row["status"] == "ok"}
    add_ids, add_x, add_y, add_counts = load_additional(folders, known_ids, known_hashes)
    model = new_mlp()
    model.fit(np.concatenate((x[train], dev_x, add_x)),
              np.concatenate((y[train], dev_y, add_y)))
    train_ids = old_ids + dev_ids + add_ids
    artifact = {"model": model, "model_name": "mlp", "feature_version": version,
                "protocol_version": 2, "label": "D >= 0.5", "train_condition": "old_plus_wave2_plus_additional",
                "train_states": train_ids, "selection_states": selection_ids,
                "known_obs_hashes": sorted(known_hashes),
                "holdout2_protocol_sha256": sha256(PROTOCOL.read_bytes())}
    out.mkdir(parents=True)
    path = out / "mlp_cu_moi.joblib"
    joblib.dump(artifact, path)
    report = {"model_sha256": sha256(path.read_bytes()), "train_states": len(train_ids),
              "positives": int(y[train].sum() + dev_y.sum() + add_y.sum()),
              "wave2_development": dev_counts, "additional": add_counts,
              "selection_states": len(selection_ids), "protocol_locked_at": protocol["locked_at"],
              "source_files_sha256": {folder.name: {
                  name: sha256((folder / name).read_bytes())
                  for name in ("states.csv", "branches.csv", "features.npz", "metrics.csv")}
                  for folder in folders},
              "holdout_labels_read": False}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def predict(new_model: Path, states_path: Path, features_path: Path, out: Path):
    protocol = plan()
    if out.exists():
        raise FileExistsError(out)
    state_rows = file_rows(states_path)
    if not state_rows or any("D" in row or "label" in row or "control_flag" in row for row in state_rows):
        raise ValueError("Only blind exported states are accepted")
    expected = {(row["checkpoint"], row["prefix_seed"]) for row in file_rows(EPISODES)}
    ids = [row["state_id"] for row in state_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate state_id in holdout")
    if len({row.get("obs_hash") for row in state_rows}) != len(state_rows):
        raise ValueError("Duplicate observations in blind export")
    for row in state_rows:
        if (row["split"] != "holdout2" or (row["checkpoint"], row["prefix_seed"]) not in expected
                or not row["state_id"].startswith(f"{row['checkpoint']}-{row['prefix_seed']}-")):
            raise ValueError(f"State outside locked holdout: {row['state_id']}")
    with np.load(features_path, allow_pickle=False) as data:
        feature_ids = [str(value) for value in data["state_id"]]
        matrix = np.asarray(data["features"], dtype=np.float32)
    if (len(feature_ids) != len(set(feature_ids)) or set(feature_ids) != set(ids)
            or matrix.shape != (len(ids), 512) or not np.isfinite(matrix).all()):
        raise ValueError("Blind features do not match states")
    features = dict(zip(feature_ids, matrix))
    ordered = np.stack([features[key] for key in ids])
    baseline, expanded = joblib.load(BASELINE), joblib.load(new_model)
    if expanded.get("holdout2_protocol_sha256") != sha256(PROTOCOL.read_bytes()):
        raise ValueError("Expanded model was not fit for the locked protocol")
    if baseline["feature_version"] != ENCODER_SHA256 or expanded["feature_version"] != ENCODER_SHA256:
        raise ValueError("Encoder mismatch")
    old_states = file_rows(PREPARED / "states.csv")
    old_train = [row["state_id"] for row in old_states if row["split"] == "train"]
    selection = [row["state_id"] for row in old_states if row["split"] == "validation"]
    if expanded["train_states"][:len(old_train)] != old_train or expanded["selection_states"] != selection:
        raise ValueError("Expanded model training provenance changed")
    if any(key in set(expanded["train_states"]) for key in ids):
        raise ValueError("Holdout state appears in training data")
    if any(row.get("obs_hash") in set(expanded["known_obs_hashes"]) for row in state_rows):
        raise ValueError("Holdout observation overlaps known data")
    scores = {"mlp_cu": baseline["model"].predict_proba(ordered)[:, 1],
              "mlp_cu_moi": expanded["model"].predict_proba(ordered)[:, 1]}
    out.mkdir(parents=True)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("state_id", "split", "model", "score"))
        for name, values in scores.items():
            for key, value in zip(ids, values):
                writer.writerow((key, "holdout2", name, float(value)))
    manifest = {"models": {
        "mlp_cu": {"sha256": sha256(BASELINE.read_bytes()), "train_states": old_train,
                   "selection_states": selection},
        "mlp_cu_moi": {"sha256": sha256(new_model.read_bytes()),
                       "train_states": expanded["train_states"],
                       "selection_states": expanded["selection_states"]}},
        "states_sha256": sha256(states_path.read_bytes()),
        "features_sha256": sha256(features_path.read_bytes()),
        "predictions_sha256": sha256((out / "predictions.csv").read_bytes()),
        "protocol_sha256": sha256(PROTOCOL.read_bytes()), "labels_read": False}
    from scripts.ppo_validation.holdout2 import check_manifest
    problems = check_manifest(manifest, {name: dict(zip(ids, values)) for name, values in scores.items()})
    if problems:
        raise ValueError("Prediction manifest violates Cúc's lock: " + "; ".join(problems))
    (out / "manifest.json").write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"states": len(ids), "models": list(scores), "labels_read": False}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("fit")
    train_parser.add_argument("--additional", type=Path, nargs=2, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    predict_parser = sub.add_parser("predict")
    predict_parser.add_argument("--new-model", type=Path, required=True)
    predict_parser.add_argument("--states", type=Path, required=True)
    predict_parser.add_argument("--features", type=Path, required=True)
    predict_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.additional, args.out)
    else:
        predict(args.new_model, args.states, args.features, args.out)


if __name__ == "__main__":
    main()
