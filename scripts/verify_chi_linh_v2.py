"""Kiểm độc lập artifact dự đoán V2 đóng băng của Linh trước khi nối vào β(s).

Chỉ đọc ``states.csv``/``features.npz`` của Wave 1 và các tệp đã công bố của
Linh (model, fit predictions, blind-test predictions và manifest); không đọc
``branches.csv``/``metrics.csv`` của test. Script đối chiếu:

* SHA-256 và metadata do ``scripts.chi_predictor_loader`` kiểm;
* ``predict_features`` so với ``scripts.linh_predictor.predict_u`` và các dự
  đoán đã lưu trên train/validation;
* 55/55 dự đoán test mù so với artifact và manifest test;
* thống kê ``u(s)`` và ``β(s) = 0.003 + 0.027 * u(s)`` trên validation và test mù.

Ví dụ (dùng môi trường nạp trực tiếp được pickle NumPy 2.x của sklearn):

    python -m scripts.verify_chi_linh_v2
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import torch

from mario_ppo.ppo_adaptive import beta_from_u
from scripts.chi_predictor_loader import load_frozen_predictor
from scripts.linh_predictor import predict_u

DEFAULT_MANIFEST = Path("results/ppo-adaptive/chi-verify-20261222/linh-v2-manifest.json")
DEFAULT_WAVE1 = Path("results/ppo-adaptive/hien-v2/wave1")
DEFAULT_OUT = Path("results/ppo-adaptive/chi-verify-20261222/linh-v2-verify.json")
TOLERANCE = 1e-6


def _read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _load_split(wave1, split):
    states = _read_rows(wave1 / split / "states.csv")
    ids = [str(row["state_id"]) for row in states]
    if len(ids) != len(set(ids)):
        raise ValueError(f"state_id trùng trong {split}/states.csv")
    if any(str(row.get("split", "")) != split for row in states):
        raise ValueError(f"states.csv của {split} có dòng khác split")
    with np.load(wave1 / split / "features.npz", allow_pickle=False) as data:
        feature_ids = [str(value) for value in data["state_id"].tolist()]
        features = np.asarray(data["features"], dtype=np.float32)
    if features.shape != (len(feature_ids), 512):
        raise ValueError(f"features.npz của {split} phải có shape (N, 512)")
    if set(feature_ids) != set(ids) or len(feature_ids) != len(ids):
        raise ValueError(f"state_id và features.npz của {split} không khớp")
    mapping = dict(zip(feature_ids, features))
    matrix = np.stack([mapping[sid] for sid in ids], axis=0).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"features của {split} có giá trị không hữu hạn")
    return ids, matrix


def _fit_scores(path, split, ids):
    rows = [row for row in _read_rows(path)
            if row.get("split") == split and row.get("model") == "mlp"]
    by_id = {row["state_id"]: float(row["score"]) for row in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f"fit predictions thiếu/khác state_id ở split {split}")
    return np.asarray([by_id[sid] for sid in ids], dtype=np.float64)


def _blind_scores(path, ids):
    rows = _read_rows(path)
    if len(rows) != len(ids):
        raise ValueError("blind-test predictions phải có đủ 55 dòng")
    if any(row.get("split") != "test" or row.get("model") != "mlp" for row in rows):
        raise ValueError("blind-test predictions sai split hoặc model")
    by_id = {row["state_id"]: float(row["score"]) for row in rows}
    if set(by_id) != set(ids):
        raise ValueError("blind-test predictions không khớp state_id test")
    return np.asarray([by_id[sid] for sid in ids], dtype=np.float64)


def _stats(u, beta):
    return {
        "u": {"min": float(u.min()), "max": float(u.max()), "mean": float(u.mean())},
        "beta": {"min": float(beta.min()), "max": float(beta.max()),
                 "mean": float(beta.mean())},
    }


def _max_abs_diff(left, right):
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64)
                               - np.asarray(right, dtype=np.float64))))


def verify(manifest_path=DEFAULT_MANIFEST, wave1=DEFAULT_WAVE1, out=None):
    manifest_path = Path(manifest_path)
    wave1 = Path(wave1)
    predictor = load_frozen_predictor(manifest_path)
    meta = predictor.metadata
    if meta.get("format") != "chi-frozen-u-predictor-v2" or predictor.predict_features is None:
        raise ValueError("Manifest phải là dạng V2 có predict_features")
    if meta.get("model_name") != "mlp" or meta.get("label") != "D >= 0.5":
        raise ValueError("Artifact không phải MLP nhãn chính D >= 0.5")
    if float(meta.get("threshold_D", -1)) != 0.5 or int(meta.get("feature_dim", -1)) != 512:
        raise ValueError("Artifact V2 phải có threshold_D=0.5 và 512 đặc trưng")
    if meta.get("feature_version") != meta.get("encoder_sha256"):
        raise ValueError("feature_version phải bằng SHA-256 encoder")

    if (wave1 / "test" / "metrics.csv").exists() or (wave1 / "test" / "branches.csv").exists():
        raise RuntimeError("Thư mục test có tệp nhánh/nhãn; dừng để giữ test mù")
    test_files = sorted(path.name for path in (wave1 / "test").iterdir() if path.is_file())
    if test_files != ["features.npz", "states.csv"]:
        raise RuntimeError(f"Thư mục test phải chỉ có states.csv/features.npz: {test_files}")

    fit_report = json.loads(Path(meta["fit_report"]).read_text(encoding="utf-8"))
    fit_report_matches = (
        fit_report.get("protocol_version") == 2
        and fit_report.get("label") == "D >= 0.5"
        and float(fit_report.get("threshold_D", -1)) == 0.5
        and fit_report.get("selected_model") == meta["model_name"]
        and fit_report.get("feature_version") == meta["feature_version"]
    )
    if not fit_report_matches:
        raise ValueError("fit/report.json không khớp artifact đã khóa")

    split_results = {}
    model_path = Path(meta["model"])
    feature_version = meta["feature_version"]
    for split in ("train", "validation"):
        ids, matrix = _load_split(wave1, split)
        torch_u = predictor.predict_features(torch.as_tensor(matrix, dtype=torch.float32))
        if torch_u.requires_grad:
            raise ValueError("predict_features không được tạo gradient")
        u = torch_u.detach().cpu().numpy().astype(np.float64)
        beta = beta_from_u(torch_u).detach().cpu().numpy().astype(np.float64)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
            reference = np.asarray(predict_u(model_path, matrix, feature_version), dtype=np.float64)
        stored = _fit_scores(meta["predictions"], split, ids)
        ref_diff = _max_abs_diff(u, reference)
        stored_diff = _max_abs_diff(u, stored)
        if ref_diff > TOLERANCE or stored_diff > TOLERANCE:
            raise RuntimeError(f"Sai dự đoán {split}: ref={ref_diff}, stored={stored_diff}")
        split_results[split] = {
            "states": len(ids),
            "reference": "scripts.linh_predictor.predict_u",
            "reference_max_abs_diff": ref_diff,
            "stored_fit_predictions_max_abs_diff": stored_diff,
            **_stats(u, beta),
        }

    test_ids, test_matrix = _load_split(wave1, "test")
    if len(test_ids) != 55:
        raise ValueError(f"Test phải có 55 trạng thái, nhận {len(test_ids)}")
    torch_u = predictor.predict_features(torch.as_tensor(test_matrix, dtype=torch.float32))
    u_test = torch_u.detach().cpu().numpy().astype(np.float64)
    beta_test = beta_from_u(torch_u).detach().cpu().numpy().astype(np.float64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        reference_test = np.asarray(
            predict_u(model_path, test_matrix, feature_version), dtype=np.float64)
    stored_blind = _blind_scores(meta["blind_predictions"], test_ids)
    test_ref_diff = _max_abs_diff(u_test, reference_test)
    test_stored_diff = _max_abs_diff(u_test, stored_blind)
    if test_ref_diff > TOLERANCE or test_stored_diff > TOLERANCE:
        raise RuntimeError(f"Sai dự đoán test mù: ref={test_ref_diff}, stored={test_stored_diff}")

    blind_manifest = json.loads(Path(meta["blind_manifest"]).read_text(encoding="utf-8"))
    blind_manifest_matches = (
        blind_manifest.get("model_sha256") == meta["model_sha256"]
        and blind_manifest.get("predictions_sha256") == meta["blind_predictions_sha256"]
        and int(blind_manifest.get("states", -1)) == len(test_ids)
        and blind_manifest.get("model") == meta["model_name"]
        and blind_manifest.get("label") == "D >= 0.5"
        and blind_manifest.get("feature_version") == feature_version
        and blind_manifest.get("test_feature_version_declared") is False
    )
    if not blind_manifest_matches:
        raise ValueError("blind-test/manifest.json không khớp artifact/dự đoán đã khóa")

    blind_predictions_sha_matches = (
        meta.get("blind_predictions_sha256") == blind_manifest["predictions_sha256"])
    fit_predictions_sha_matches = bool(meta.get("predictions_sha256"))

    result = {
        "manifest": manifest_path.as_posix(),
        "manifest_sha256": meta["manifest_sha256"],
        "predictor": {
            "format": meta["format"],
            "model": meta["model"],
            "model_name": meta["model_name"],
            "model_sha256": meta["model_sha256"],
            "encoder_sha256": meta["encoder_sha256"],
            "feature_version": feature_version,
            "protocol_version": meta["protocol_version"],
            "label": meta["label"],
            "threshold_D": meta["threshold_D"],
            "feature_dim": meta["feature_dim"],
            "predictions": meta["predictions"],
            "predictions_sha256": meta.get("predictions_sha256"),
            "blind_predictions": meta["blind_predictions"],
            "blind_predictions_sha256": meta.get("blind_predictions_sha256"),
            "blind_manifest": meta["blind_manifest"],
            "fit_report": meta["fit_report"],
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
            "joblib": __import__("joblib").__version__,
            "torch": torch.__version__,
        },
        "checks": {
            "all_passed": True,
            "manifest_hashes_verified_by_loader": True,
            "fit_report_matches": fit_report_matches,
            "blind_manifest_matches": blind_manifest_matches,
            "fit_predictions_sha256_matches": fit_predictions_sha_matches,
            "blind_predictions_sha256_matches": blind_predictions_sha_matches,
            "blind_test_states": len(test_ids),
            "blind_test_covered": len(test_ids),
            "test_feature_version_declared": False,
            "test_labels_used": False,
            "test_files_inspected": test_files,
        },
        "splits": {
            **split_results,
            "blind_test": {
                "states": len(test_ids),
                "reference": "scripts.linh_predictor.predict_u",
                "reference_max_abs_diff": test_ref_diff,
                "stored_blind_predictions_max_abs_diff": test_stored_diff,
                **_stats(u_test, beta_test),
            },
        },
    }
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--wave1", type=Path, default=DEFAULT_WAVE1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = verify(args.manifest, args.wave1, args.out)
    summary = {
        "out": args.out.as_posix(),
        "max_abs_diff": {
            split: {
                key: value for key, value in values.items()
                if key.endswith("max_abs_diff")
            }
            for split, values in result["splits"].items()
        },
        "validation_beta_mean": result["splits"]["validation"]["beta"]["mean"],
        "blind_test_beta_mean": result["splits"]["blind_test"]["beta"]["mean"],
        "checks": result["checks"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
