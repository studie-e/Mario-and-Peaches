"""Train Linh's state-importance predictor, then score blind test states.

The primary label is D >= 0.5 in Cúc's locked V2 supplement. Fit and model
selection use train/validation labels only. Test labels are opened by Cúc after
the model and predictions have been frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SPLITS = ("train", "validation")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_dataset(states_path: Path, features_path: Path, metrics_path: Path, threshold: float):
    if threshold != 0.5:
        raise ValueError("Locked D threshold is 0.5")
    states = _rows(states_path)
    metrics = _rows(metrics_path)
    if not states or not metrics:
        raise ValueError("states.csv and metrics.csv must be nonempty")
    ids = [row["state_id"].strip() for row in states]
    if any(not key for key in ids) or len(ids) != len(set(ids)):
        raise ValueError("state_id must be nonempty and unique")
    if {row["split"] for row in states} != set(SPLITS):
        raise ValueError("Require train and validation labels only; test labels must stay blind")
    feature_versions = {row["feature_version"] for row in states}
    if len(feature_versions) != 1 or not next(iter(feature_versions)).strip():
        raise ValueError("All features must use one frozen encoder/version")
    for group_key in ("origin_episode", "obs_hash"):
        groups = {}
        for row in states:
            value = row[group_key].strip()
            if not value:
                raise ValueError(f"Missing {group_key} for {row['state_id']}")
            if group_key == "origin_episode":
                value = row["checkpoint_sha256"].strip() + ":" + value
            previous = groups.setdefault(value, row["split"])
            if previous != row["split"]:
                raise ValueError(f"{group_key} leakage across splits: {value}")
    with np.load(features_path) as data:
        feature_ids = [str(x) for x in data["state_id"]]
        features = np.asarray(data["features"], dtype=np.float32)
    if features.shape != (len(feature_ids), 512) or not np.isfinite(features).all():
        raise ValueError("features.npz must contain finite (N, 512) features")
    if len(feature_ids) != len(set(feature_ids)) or set(feature_ids) != set(ids):
        raise ValueError("Feature IDs must match states.csv exactly")
    feature_map = dict(zip(feature_ids, features))
    metric_ids = [row["state_id"].strip() for row in metrics]
    if len(metric_ids) != len(set(metric_ids)) or set(metric_ids) != set(ids):
        raise ValueError("Metric IDs must match states.csv exactly")
    metric_map = {row["state_id"]: row for row in metrics}
    x = np.stack([feature_map[key] for key in ids])
    d = np.asarray([float(metric_map[key].get("D", "nan")) for key in ids])
    if not np.isfinite(d).all() or np.any((d < 0) | (d > 1)):
        raise ValueError("D values must be finite and in [0, 1]")
    y = (d >= threshold - 1e-9).astype(np.int8)
    entropy = np.asarray([float(row["entropy"]) for row in states])
    if not np.isfinite(entropy).all():
        raise ValueError("Entropy values must be finite")
    return states, x, d, y, entropy, next(iter(feature_versions))


def _score(y: np.ndarray, scores: np.ndarray) -> dict:
    if len(np.unique(y)) != 2:
        raise ValueError("Evaluation split needs both classes to report PR-AUC")
    n_top = max(1, round(len(y) * .2))
    cut = np.sort(scores)[-n_top]
    above, tied = scores > cut, scores == cut
    top_positive_rate = float((y[above].sum() + (n_top - above.sum()) * y[tied].mean()) / n_top)
    return {"pr_auc": float(average_precision_score(y, scores)),
            "positive_rate_top20": top_positive_rate, "top20_n": int(n_top),
            "positives": int(y.sum()), "states": int(len(y))}


def train(states_path: Path, features_path: Path, metrics_path: Path,
          threshold: float, out: Path) -> dict:
    if (out / "frozen_predictor.joblib").exists():
        raise FileExistsError("Frozen predictor already exists; use a new output directory")
    states, x, d, y, entropy, version = load_dataset(states_path, features_path, metrics_path, threshold)
    indices = {split: np.flatnonzero([row["split"] == split for row in states]) for split in SPLITS}
    for split, minimum in (("train", 10), ("validation", 3)):
        positives = int(y[indices[split]].sum())
        negatives = int(len(indices[split]) - positives)
        if min(positives, negatives) < minimum:
            raise ValueError(f"{split} needs at least {minimum} states per D class; has {positives} positive, {negatives} negative")
    train_idx = indices["train"]
    prevalence = float(y[train_idx].mean())
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=17)),
        "forest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=3, random_state=17),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0,
                                                             max_iter=400, random_state=17)),
    }
    scores = {}
    scores["constant"] = np.full(len(states), prevalence)
    scores["random"] = np.asarray([int(hashlib.sha256(row["state_id"].encode()).hexdigest()[:8], 16) / 0xffffffff
                                   for row in states])
    # Monotone scores preserve the ranking needed for PR-AUC and top-20 analysis.
    scores["entropy_high"] = entropy
    scores["entropy_low"] = -entropy
    for name, model in models.items():
        model.fit(x[train_idx], y[train_idx])
        scores[name] = model.predict_proba(x)[:, 1]
    validation = indices["validation"]
    ranking = sorted(models, key=lambda name: (-_score(y[validation], scores[name][validation])["pr_auc"], name))
    selected = ranking[0]
    report = {"protocol_version": 2, "label": "D >= 0.5", "threshold_D": threshold, "feature_version": version, "selected_model": selected,
              "selection_rule": "highest validation PR-AUC among fitted models; alphabetical tie break",
              "splits": {split: {name: _score(y[idx], values[idx]) for name, values in scores.items()}
                         for split, idx in indices.items()}}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("state_id", "split", "model", "score", "label", "D", "feature_version"))
        writer.writeheader()
        for i, row in enumerate(states):
            for name, values in scores.items():
                if name not in models:
                    continue  # Cúc's evaluator adds its own constant and entropy baselines.
                writer.writerow({"state_id": row["state_id"], "split": row["split"], "model": name,
                                 "score": float(values[i]), "label": int(y[i]), "D": float(d[i]),
                                 "feature_version": version})
    joblib.dump({"model": models[selected], "model_name": selected, "feature_version": version,
                 "protocol_version": 2, "label": "D >= 0.5", "threshold_D": threshold},
                out / "frozen_predictor.joblib")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def predict_u(model_path: Path, features: np.ndarray, feature_version: str) -> np.ndarray:
    """Frozen u(s) in [0, 1] for Chi's beta(s) integration."""
    artifact = joblib.load(model_path)
    if artifact.get("protocol_version") != 2 or artifact.get("label") != "D >= 0.5":
        raise ValueError("Expected a frozen V2 D predictor")
    if artifact["feature_version"] != feature_version:
        raise ValueError("Feature version does not match frozen predictor")
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 512 or not np.isfinite(features).all():
        raise ValueError("Expected finite (N, 512) features")
    return np.clip(artifact["model"].predict_proba(features)[:, 1], 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--d-threshold", type=float, required=True,
                        help="Threshold locked by Cúc before opening the test split")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = train(args.states, args.features, args.metrics, args.d_threshold, args.out)
    print(json.dumps({"selected_model": report["selected_model"],
                      "validation": report["splits"]["validation"][report["selected_model"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
