"""Score Cúc's blind test states with an already frozen Linh predictor.

Only states.csv and features.npz are read; test labels must remain with Cúc.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from scripts.linh_predictor import predict_u


def score_blind(model_path: Path, states_path: Path, features_path: Path, out: Path) -> dict:
    if (out / "predictions.csv").exists() or (out / "manifest.json").exists():
        raise FileExistsError("Blind test predictions are frozen; use a new output directory")
    artifact = joblib.load(model_path)
    if artifact.get("protocol_version") != 2 or artifact.get("label") != "D >= 0.5" or not artifact.get("model_name"):
        raise ValueError("Expected a frozen V2 D predictor, not a pilot smoke model")
    with states_path.open(encoding="utf-8-sig", newline="") as stream:
        states = list(csv.DictReader(stream))
    ids = [row["state_id"].strip() for row in states]
    if not ids or len(ids) != len(set(ids)) or {row["split"] for row in states} != {"test"}:
        raise ValueError("Expected unique IDs in a blind test-only states.csv")
    if any(key in states[0] for key in ("D", "D_cv", "label", "flag")):
        raise ValueError("Blind test states must not contain outcome labels")
    versions = {row.get("feature_version", "") for row in states}
    if versions != {""} and versions != {artifact["feature_version"]}:
        raise ValueError("Test feature version does not match frozen predictor")
    with np.load(features_path) as data:
        feature_ids = [str(value) for value in data["state_id"]]
        features = np.asarray(data["features"], dtype=np.float32)
    if len(feature_ids) != len(set(feature_ids)) or set(feature_ids) != set(ids) or features.shape != (len(ids), 512):
        raise ValueError("Test feature IDs or shape do not match states.csv")
    feature_map = dict(zip(feature_ids, features))
    scores = predict_u(model_path, np.stack([feature_map[key] for key in ids]), artifact["feature_version"])
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions.csv"
    with predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("state_id", "split", "model", "score"),
                                lineterminator="\n")
        writer.writeheader()
        for key, score in zip(ids, scores):
            writer.writerow({"state_id": key, "split": "test", "model": artifact["model_name"],
                             "score": float(score)})
    report = {"model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
              "model": artifact["model_name"], "states": len(ids),
              "label": artifact["label"], "feature_version": artifact["feature_version"],
              "test_feature_version_declared": versions != {""}}
    (out / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score_blind(args.model, args.states, args.features, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
