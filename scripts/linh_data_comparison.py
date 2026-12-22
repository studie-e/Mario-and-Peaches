"""Controlled old versus old+Wave2 MLP comparison for Linh.

Wave2 A11/A33 are development training data. The official held-out set is
scored only after Cuc locks its protocol and hands over blind features.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.linh_predictor import load_dataset


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "results/ppo-adaptive/hien-v2/wave1/linh/prepared"
OLD_MODEL = ROOT / "results/ppo-adaptive/hien-v2/wave1/linh/fit/frozen_predictor.joblib"
OLD_TEST_STATES = ROOT / "results/ppo-adaptive/hien-v2/wave1/test/states.csv"
ZIP = ROOT / "results/ppo-adaptive/hien-v2/Hien-Linh-A11-A33-development.zip"
ENCODER_SHA256 = "8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191"
CHECKPOINT_SHA256 = {
    "A11": "ce35b54e920a80daf8d034ce0c7c9d3716cccd6676f2b0676d05e9a75f35ef53",
    "A33": "4780d81a18ff4638db0337d4f80be1cb5bd1e5400b48dfc90fb7335eb2788d89",
}


def rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def file_rows(path: Path) -> list[dict[str, str]]:
    return rows(path.read_bytes())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def new_mlp():
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(32,), alpha=1.0, max_iter=400, random_state=17))


def load_development(old_states: list[dict[str, str]]):
    if len({row["state_id"] for row in old_states}) != len(old_states):
        raise ValueError("Duplicate old state_id")
    old_hashes = {row["obs_hash"] for row in old_states}
    old_episodes = {(row["checkpoint_sha256"], row["prefix_seed"]) for row in old_states}
    for row in file_rows(OLD_TEST_STATES):
        if row.get("obs_hash"):
            old_hashes.add(row["obs_hash"])
    ids, vectors, labels, entropy, episodes, hashes = [], [], [], [], set(), set()
    counts = {}
    with zipfile.ZipFile(ZIP) as archive:
        names = {info.filename for info in archive.infolist()}
        if len(names) != len(archive.infolist()) or any(".." in Path(name).parts for name in names):
            raise ValueError("Unsafe or duplicate ZIP entries")
        expected = {f"{checkpoint}/{name}" for checkpoint in CHECKPOINT_SHA256
                    for name in ("states.csv", "branches.csv", "features.npz", "plan.json", "metrics.csv")}
        expected |= {"README.txt", "SHA256SUMS"}
        if names != expected:
            raise ValueError(f"Unexpected ZIP members: {names ^ expected}")
        checksums = {}
        for line in archive.read("SHA256SUMS").decode("ascii").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            if name in checksums:
                raise ValueError(f"Duplicate checksum: {name}")
            checksums[name] = digest
        if set(checksums) != names - {"SHA256SUMS"}:
            raise ValueError("ZIP checksum manifest is incomplete")
        for name, digest in checksums.items():
            if sha256(archive.read(name)) != digest:
                raise ValueError(f"ZIP checksum mismatch: {name}")
        for checkpoint in CHECKPOINT_SHA256:
            state_rows = rows(archive.read(f"{checkpoint}/states.csv"))
            metric_rows = rows(archive.read(f"{checkpoint}/metrics.csv"))
            with np.load(io.BytesIO(archive.read(f"{checkpoint}/features.npz")), allow_pickle=False) as data:
                feature_ids = [str(value) for value in data["state_id"]]
                matrix = np.asarray(data["features"], dtype=np.float32)
            if len(feature_ids) != len(set(feature_ids)) or matrix.shape != (len(feature_ids), 512) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid features: {checkpoint}")
            feature_map = dict(zip(feature_ids, matrix))
            state_map = {row["state_id"]: row for row in state_rows if row["status"] == "ok"}
            if len(state_map) != len(feature_ids) or set(state_map) != set(feature_ids):
                raise ValueError(f"Features do not match reached states: {checkpoint}")
            metric_ids = [row["state_id"] for row in metric_rows]
            if len(metric_ids) != len(set(metric_ids)) or set(metric_ids) != set(state_map):
                raise ValueError(f"Metrics do not match reached states: {checkpoint}")
            positives = 0
            for metric in metric_rows:
                key = metric["state_id"]
                state = state_map[key]
                if state["checkpoint"] != checkpoint or state["episode"] != metric["episode"]:
                    raise ValueError(f"Checkpoint/episode mismatch: {key}")
                episode = (CHECKPOINT_SHA256[checkpoint], state["prefix_seed"])
                image_hash = state["obs_hash"]
                if (key in ids or key in {row["state_id"] for row in old_states}
                        or episode in old_episodes or image_hash in old_hashes or image_hash in hashes):
                    raise ValueError(f"Development overlaps old data or itself: {key}")
                d = float(metric["D"])
                label = int(d >= 0.5 - 1e-9)
                if not np.isfinite(d) or not 0 <= d <= 1 or label != int(metric["label"]):
                    raise ValueError(f"Invalid D/label: {key}")
                h = float(state["entropy"])
                if not np.isfinite(h):
                    raise ValueError(f"Invalid entropy: {key}")
                ids.append(key)
                vectors.append(feature_map[key])
                labels.append(label)
                entropy.append(h)
                episodes.add(episode)
                hashes.add(image_hash)
                positives += label
            counts[checkpoint] = {"states": len(metric_rows), "episodes": len({r["episode"] for r in metric_rows}),
                                  "positives": positives}
    return ids, np.stack(vectors), np.asarray(labels, dtype=np.int8), np.asarray(entropy), counts


def fit(out: Path):
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    states, x, _, y, entropy, version = load_dataset(
        PREPARED / "states.csv", PREPARED / "features.npz", PREPARED / "metrics.csv", 0.5)
    if version != ENCODER_SHA256:
        raise ValueError("Old feature encoder changed")
    ids_new, x_new, y_new, _, counts = load_development(states)
    train = np.asarray([row["split"] == "train" for row in states])
    validation = ~train
    if (int(train.sum()), int(validation.sum()), int(y[train].sum()), int(y[validation].sum())) != (116, 22, 14, 6):
        raise ValueError("Old split/counts changed")
    frozen = joblib.load(OLD_MODEL)
    if frozen["model_name"] != "mlp" or frozen["feature_version"] != version:
        raise ValueError("Frozen baseline is not the expected MLP")
    models = {"old": new_mlp(), "old_plus_wave2_development": new_mlp()}
    models["old"].fit(x[train], y[train])
    models["old_plus_wave2_development"].fit(
        np.concatenate((x[train], x_new)), np.concatenate((y[train], y_new)))
    old_scores = models["old"].predict_proba(x[validation])[:, 1]
    frozen_scores = frozen["model"].predict_proba(x[validation])[:, 1]
    if not np.allclose(old_scores, frozen_scores, rtol=0, atol=1e-7):
        raise ValueError("Old MLP does not reproduce the frozen baseline")
    diagnostic = {name: float(average_precision_score(y[validation], model.predict_proba(x[validation])[:, 1]))
                  for name, model in models.items()}
    diagnostic["entropy_low"] = float(average_precision_score(y[validation], -entropy[validation]))
    report = {
        "status": "trained; independent held-out scores pending Cuc's locked set",
        "label": "D >= 0.5", "feature_version": version,
        "architecture": "StandardScaler + MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=400, random_state=17)",
        "old_train": {"states": int(train.sum()), "positives": int(y[train].sum())},
        "added_development": counts,
        "expanded_train": {"states": int(train.sum() + len(ids_new)), "positives": int(y[train].sum() + y_new.sum())},
        "old_validation_diagnostic_only": {"states": int(validation.sum()), "positives": int(y[validation].sum()),
                                           "pr_auc": diagnostic,
                                           "caution": "Old validation selected the original MLP; not a new independent comparison."},
        "source_zip_sha256": sha256(ZIP.read_bytes()),
        "old_model_reproduced_atol": 1e-7,
        "new_holdout_read": False,
    }
    out.mkdir(parents=True)
    for name, model in models.items():
        joblib.dump({"model": model, "model_name": "mlp", "feature_version": version,
                     "protocol_version": 2, "label": "D >= 0.5", "train_condition": name}, out / f"{name}.joblib")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def predict(models_dir: Path, states_path: Path, features_path: Path, out: Path):
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    state_rows = file_rows(states_path)
    if not state_rows or any("D" in row or "label" in row for row in state_rows):
        raise ValueError("Blind states only: no D or label columns")
    ids = [row["state_id"] for row in state_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate state_id")
    old_rows = file_rows(PREPARED / "states.csv") + file_rows(OLD_TEST_STATES)
    old_ids = {row["state_id"] for row in old_rows}
    old_hashes = {row["obs_hash"] for row in old_rows if row.get("obs_hash")}
    with zipfile.ZipFile(ZIP) as archive:
        development = [row for checkpoint in CHECKPOINT_SHA256
                       for row in rows(archive.read(f"{checkpoint}/states.csv")) if row["status"] == "ok"]
    development_ids = {row["state_id"] for row in development}
    development_hashes = {row["obs_hash"] for row in development}
    for row in state_rows:
        if row["state_id"] in old_ids | development_ids or row.get("obs_hash") in old_hashes | development_hashes:
            raise ValueError(f"Blind set overlaps known data: {row['state_id']}")
    with np.load(features_path, allow_pickle=False) as data:
        feature_ids = [str(value) for value in data["state_id"]]
        matrix = np.asarray(data["features"], dtype=np.float32)
    if len(feature_ids) != len(set(feature_ids)) or set(feature_ids) != set(ids) or matrix.shape != (len(ids), 512) or not np.isfinite(matrix).all():
        raise ValueError("Blind features mismatch")
    feature_map = dict(zip(feature_ids, matrix))
    ordered = np.stack([feature_map[key] for key in ids])
    artifacts = {name: joblib.load(models_dir / f"{name}.joblib")
                 for name in ("old", "old_plus_wave2_development")}
    if any(artifact["feature_version"] != ENCODER_SHA256 for artifact in artifacts.values()):
        raise ValueError("Encoder mismatch")
    predictions = {name: artifact["model"].predict_proba(ordered)[:, 1]
                   for name, artifact in artifacts.items()}
    if "entropy" not in state_rows[0]:
        raise ValueError("Blind states need entropy for the fixed baseline")
    entropy = np.asarray([float(row["entropy"]) for row in state_rows])
    if not np.isfinite(entropy).all():
        raise ValueError("Invalid blind entropy")
    out.mkdir(parents=True)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("state_id", "old_mlp", "old_plus_wave2_mlp", "entropy_low"))
        for i, key in enumerate(ids):
            writer.writerow((key, float(predictions["old"][i]),
                             float(predictions["old_plus_wave2_development"][i]), float(-entropy[i])))
    manifest = {"states": len(ids), "features_sha256": sha256(features_path.read_bytes()),
                "states_sha256": sha256(states_path.read_bytes()),
                "models_sha256": {name: sha256((models_dir / f"{name}.joblib").read_bytes()) for name in artifacts},
                "predictions_sha256": sha256((out / "predictions.csv").read_bytes()),
                "labels_read": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("fit")
    train_parser.add_argument("--out", type=Path, required=True)
    predict_parser = sub.add_parser("predict")
    predict_parser.add_argument("--models", type=Path, required=True)
    predict_parser.add_argument("--states", type=Path, required=True)
    predict_parser.add_argument("--features", type=Path, required=True)
    predict_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.out)
    else:
        predict(args.models, args.states, args.features, args.out)


if __name__ == "__main__":
    main()
