"""Protect the locked V2 label and the blind-test boundary."""

import csv

import numpy as np
import pytest

from scripts.linh_predictor import load_dataset, train
from scripts.linh_score_blind import score_blind


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _dataset(tmp_path):
    rng = np.random.default_rng(17)
    states, metrics = [], []
    features = rng.normal(size=(40, 512)).astype(np.float32)
    for i in range(40):
        split = "train" if i < 28 else "validation"
        states.append({"state_id": f"s{i}", "split": split, "origin_episode": str(i),
                       "obs_hash": f"image{i}", "checkpoint_sha256": "checkpoint",
                       "feature_version": "encoder-v2", "entropy": float(abs(features[i, 0]))})
        metrics.append({"state_id": f"s{i}", "D": float(i % 2), "D_cv": float(1 - i % 2)})
    _csv(tmp_path / "states.csv", states)
    _csv(tmp_path / "metrics.csv", metrics)
    np.savez(tmp_path / "features.npz", state_id=[row["state_id"] for row in states], features=features)
    return states, metrics


def test_v2_uses_plain_D_and_refuses_test_labels(tmp_path):
    states, metrics = _dataset(tmp_path)
    _, _, _, labels, _, _ = load_dataset(tmp_path / "states.csv", tmp_path / "features.npz",
                                          tmp_path / "metrics.csv", 0.5)
    assert labels.tolist() == [i % 2 for i in range(40)]
    states[-1]["split"] = "test"
    _csv(tmp_path / "states.csv", states)
    with pytest.raises(ValueError, match="test labels must stay blind"):
        load_dataset(tmp_path / "states.csv", tmp_path / "features.npz", tmp_path / "metrics.csv", 0.5)


def test_freeze_then_score_blind_test_once(tmp_path):
    _dataset(tmp_path)
    out = tmp_path / "fit"
    report = train(tmp_path / "states.csv", tmp_path / "features.npz", tmp_path / "metrics.csv", 0.5, out)
    assert report["label"] == "D >= 0.5" and set(report["splits"]) == {"train", "validation"}
    with pytest.raises(FileExistsError, match="already exists"):
        train(tmp_path / "states.csv", tmp_path / "features.npz", tmp_path / "metrics.csv", 0.5, out)
    _csv(tmp_path / "test_states.csv", [{"state_id": "test0", "split": "test"},
                                         {"state_id": "test1", "split": "test"}])
    np.savez(tmp_path / "test_features.npz", state_id=["test1", "test0"],
             features=np.zeros((2, 512), dtype=np.float32))
    blind_out = tmp_path / "blind"
    manifest = score_blind(out / "frozen_predictor.joblib", tmp_path / "test_states.csv",
                           tmp_path / "test_features.npz", blind_out)
    assert manifest["states"] == 2 and not manifest["test_feature_version_declared"]
    rows = list(csv.DictReader((blind_out / "predictions.csv").open(encoding="utf-8")))
    assert {row["state_id"] for row in rows} == {"test0", "test1"}
    assert set(rows[0]) == {"state_id", "split", "model", "score"}
    assert b"\r\n" not in (blind_out / "predictions.csv").read_bytes()
    with pytest.raises(FileExistsError, match="frozen"):
        score_blind(out / "frozen_predictor.joblib", tmp_path / "test_states.csv",
                    tmp_path / "test_features.npz", blind_out)
