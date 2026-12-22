"""Exploratory PCA/policy-feature and continuous-D experiments for Linh.

Uses only Wave 1 train/validation plus the previously analysed A11/A33 Wave 2
development data. Neither Wave 1 test nor holdout2 labels are read.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.linh_data_comparison import (PREPARED, ROOT, ZIP,
                                          file_rows, load_dataset,
                                          load_development, new_mlp)


RAW = ROOT / "results/ppo-adaptive/hien-v2/wave1"
POLICY_FIELDS = ["entropy", *[f"p{i}" for i in range(7)], "critic"]


def policy_rows():
    mapped = {}
    for split in ("train", "validation"):
        for row in file_rows(RAW / split / "states.csv"):
            if row["status"] == "ok":
                if row["state_id"] in mapped:
                    raise ValueError(f"Duplicate state: {row['state_id']}")
                mapped[row["state_id"]] = row
    with zipfile.ZipFile(ZIP) as archive:
        for checkpoint in ("A11", "A33"):
            source = archive.read(f"{checkpoint}/states.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(source)):
                if row["status"] == "ok":
                    if row["state_id"] in mapped:
                        raise ValueError(f"Duplicate state: {row['state_id']}")
                    mapped[row["state_id"]] = row
    return mapped


def load():
    data = ROOT / "results/ppo-adaptive/hien-v2/expanded-development"
    states, cnn, d, labels, entropy, version = load_dataset(
        data / "states.csv", data / "features.npz", data / "metrics.csv", 0.5)
    old_states = file_rows(PREPARED / "states.csv")
    development_ids = load_development(old_states)[0]
    ordered_ids = ([row["state_id"] for row in old_states if row["split"] == "train"]
                   + development_ids
                   + [row["state_id"] for row in old_states if row["split"] == "validation"])
    positions = {row["state_id"]: i for i, row in enumerate(states)}
    if len(positions) != len(states) or set(positions) != set(ordered_ids):
        raise ValueError("Expanded development IDs differ from the frozen comparison")
    order = [positions[key] for key in ordered_ids]
    states = [states[i] for i in order]
    cnn, d, labels, entropy = (array[order] for array in (cnn, d, labels, entropy))
    source = policy_rows()
    expected = {row["state_id"] for row in states}
    if not expected <= source.keys():
        raise ValueError(f"Missing policy features: {expected - source.keys()}")
    policy = np.asarray([[float(source[row["state_id"]][field]) for field in POLICY_FIELDS]
                         for row in states], dtype=np.float32)
    if not np.isfinite(policy).all() or not np.allclose(policy[:, 1:8].sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid policy statistics")
    if not np.allclose(policy[:, 0], entropy, rtol=0, atol=1e-5):
        raise ValueError("Entropy mismatch between prepared and raw data")
    if version != "8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191":
        raise ValueError("Encoder changed")
    matrix = np.concatenate((cnn, policy), axis=1)
    groups = np.asarray([f"{row['checkpoint_sha256']}:{row['prefix_seed']}" for row in states])
    train = np.asarray([row["split"] == "train" for row in states])
    if (int(train.sum()), int((~train).sum()), int(labels[train].sum()), int(labels[~train].sum())) != (162, 22, 27, 6):
        raise ValueError("Development split/counts changed")
    return states, matrix, d, labels, entropy, groups, train


def pca_features(include_policy: bool):
    steps = [("cnn", make_pipeline(StandardScaler(), PCA(n_components=32,
              svd_solver="randomized", random_state=17)), slice(0, 512))]
    if include_policy:
        steps.append(("policy", StandardScaler(), slice(512, 521)))
    return ColumnTransformer(steps)


def models():
    mlp = lambda: MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0,
                                max_iter=400, random_state=17)
    return {
        "mlp_512_baseline": (lambda: new_mlp(), "cnn_only"),
        "mlp_pca32": (lambda: make_pipeline(pca_features(False), mlp()), "binary"),
        "mlp_pca32_policy": (lambda: make_pipeline(pca_features(True), mlp()), "binary"),
        "mlp_policy_only": (lambda: make_pipeline(StandardScaler(), mlp()), "policy_only"),
        "ridge_D_pca32_policy": (lambda: make_pipeline(pca_features(True), Ridge(alpha=10.0)), "continuous"),
        "huber_D_pca32_policy": (lambda: make_pipeline(pca_features(True), HuberRegressor(
            alpha=10.0, epsilon=1.35, max_iter=300)), "continuous"),
        "mlp_D_pca32_policy": (lambda: make_pipeline(pca_features(True), MLPRegressor(
            hidden_layer_sizes=(32,), alpha=1.0, max_iter=400, random_state=17)), "continuous"),
    }


def score(label, d, prediction, kind):
    result = {"pr_auc_D_ge_0_5": float(average_precision_score(label, prediction)),
              "spearman_D": float(spearmanr(d, prediction).statistic)}
    if kind == "continuous":
        result["mae_D"] = float(mean_absolute_error(d, prediction))
    return result


def run(out: Path):
    if out.exists():
        raise FileExistsError(out)
    states, matrix, d, y, entropy, groups, train = load()
    x_train, x_val = matrix[train], matrix[~train]
    y_train, y_val = y[train], y[~train]
    d_train, d_val = d[train], d[~train]
    group_train = groups[train]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=17)
    splits = list(splitter.split(x_train, y_train, group_train))
    if any(len(np.unique(y_train[hold])) < 2 for _, hold in splits):
        raise ValueError("A development CV fold has only one D class")
    results = {}
    oof_predictions = {}
    for name, (build, kind) in models().items():
        cv_pred = np.empty(len(x_train), dtype=float)
        for fit_idx, hold_idx in splits:
            estimator = build()
            selected = (x_train[:, 512:] if kind == "policy_only" else
                        x_train[:, :512] if kind == "cnn_only" else x_train)
            estimator.fit(selected[fit_idx], d_train[fit_idx] if kind == "continuous" else y_train[fit_idx])
            values = estimator.predict(selected[hold_idx]) if kind == "continuous" else estimator.predict_proba(selected[hold_idx])[:, 1]
            cv_pred[hold_idx] = np.clip(values, 0, 1)
        oof_predictions[name] = cv_pred.copy()
        estimator = build()
        selected_train = (x_train[:, 512:] if kind == "policy_only" else
                          x_train[:, :512] if kind == "cnn_only" else x_train)
        selected_val = (x_val[:, 512:] if kind == "policy_only" else
                        x_val[:, :512] if kind == "cnn_only" else x_val)
        estimator.fit(selected_train, d_train if kind == "continuous" else y_train)
        values = estimator.predict(selected_val) if kind == "continuous" else estimator.predict_proba(selected_val)[:, 1]
        results[name] = {"train_episode_group_cv": score(y_train, d_train, cv_pred, kind),
                         "old_wave1_validation": score(y_val, d_val, np.clip(values, 0, 1), kind)}
    results["entropy_low"] = {
        "train_episode_group_cv": score(y_train, d_train, -entropy[train], "ranking"),
        "old_wave1_validation": score(y_val, d_val, -entropy[~train], "ranking")}
    episode_ids = sorted(set(group_train))
    episode_positions = {key: np.flatnonzero(group_train == key) for key in episode_ids}
    rng = np.random.default_rng(0)
    differences = []
    for _ in range(2000):
        sampled = rng.choice(episode_ids, size=len(episode_ids), replace=True)
        indices = np.concatenate([episode_positions[key] for key in sampled])
        if y_train[indices].sum() == 0:
            continue
        differences.append(average_precision_score(y_train[indices], oof_predictions["mlp_pca32_policy"][indices])
                           - average_precision_score(y_train[indices], oof_predictions["mlp_512_baseline"][indices]))
    interval = [float(v) for v in np.quantile(differences, [0.025, 0.975])]
    report = {"purpose": "exploratory; does not replace locked holdout2 MLP pair",
              "train_states": int(train.sum()), "train_episodes": int(len(set(group_train))),
              "train_positives": int(y_train.sum()), "validation_states": int((~train).sum()),
              "validation_positives": int(y_val.sum()),
              "folds": [{"states": len(hold), "episodes": len(set(group_train[hold])),
                         "positives": int(y_train[hold].sum())} for _, hold in splits],
              "input": "frozen CNN 512; policy candidates add entropy, p0..p6, critic from pre-action states only",
              "target": "D from branch outcomes; binary at D >= 0.5 or continuous D regression",
              "results": results,
              "paired_episode_bootstrap_pca_policy_minus_mlp512": {
                  "draws": 2000, "valid_draws": len(differences), "seed": 0,
                  "pr_auc_difference_95_interval": interval},
              "holdout2_labels_read": False,
              "warning": "Wave 1 validation helped select the original MLP; CV is exploratory and from already analysed development data."}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
