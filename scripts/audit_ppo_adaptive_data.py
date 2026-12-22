"""Kiểm dữ liệu thật đã có trên main cho phần PPO thích nghi của Chi.

Dùng bổ sung giao thức V2 của Cúc: nhãn chính là ``D >= 0.5`` (tức
``D >= 0.5 - 1e-9``), ``D_cv`` chỉ là chỉ báo phụ; pilot và ba ca minh họa tách
khỏi 100 luật Wave 1. Script đọc các thư mục demo/pilot/validation-demo, ba
thư mục Wave 1 train/validation/test, các tệp gốc ``metrics.csv``,
``excluded.csv``, ``counts.json``, ``split_summary.csv`` và bảng chia mẫu của
Cúc; kiểm khóa trùng, đủ bộ bảy hành động, ``obs_hash``, ``features.npz``, tính
lại metric và thử dựng mục tiêu loss phụ từ nhánh thật. Không chạy mô hình,
không đọc nhãn/nhánh test, không sửa dữ liệu của người khác.

Chạy không cần mô phỏng:

    python -m scripts.audit_ppo_adaptive_data --out results/ppo-adaptive/chi-verify-20261222/data-audit.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mario_ppo.ppo_adaptive import branch_aux_targets

WAVE1 = Path("results/ppo-adaptive/hien-v2/wave1")
FOLDERS = {
    "hien_demo": Path("results/ppo-adaptive/hien-v2/demo"),
    "hien_pilot": Path("results/ppo-adaptive/hien-v2/pilot"),
    "validation_demo": Path("results/ppo-validation"),
    "wave1_train": WAVE1 / "train",
    "wave1_validation": WAVE1 / "validation",
    "wave1_test": WAVE1 / "test",
}
SPLIT_FILE = Path("results/ppo-adaptive/cuc/predictor-splits-v1.csv")
CUC_METRICS = Path("results/ppo-adaptive/cuc/metrics.csv")
SUPPLEMENT_FILE = Path("results/ppo-validation/protocol_supplement.json")
PRIMARY_THRESHOLD = 0.5
PRIMARY_EPS = 1e-9


def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def cv_gap(y):
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return float("nan")
    gaps = []
    for k in range(len(y)):
        q = np.delete(y, k, 0).mean(0)
        top = np.isclose(q, q.max())
        bottom = np.isclose(q, q.min())
        gaps.append(float(((top / top.sum() - bottom / bottom.sum()) @ y[k])))
    value = float(np.mean(gaps))
    return 0.0 if abs(value) < 1e-12 else value


def cv_regret(y, p):
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return float("nan")
    values = []
    for k in range(len(y)):
        q = y[k]
        left = np.delete(y, k, 0).mean(0)
        top = np.isclose(left, left.max())
        values.append(float(((top / top.sum()) - p) @ q))
    return float(np.mean(values))


def _truthy_valid(value):
    return str(value).strip().lower() in ("1", "true")


def _primary_positive(value):
    return float(value) >= PRIMARY_THRESHOLD - PRIMARY_EPS


def audit_folder(name, folder):
    folder = Path(folder)
    states = read(folder / "states.csv")
    branches_present = (folder / "branches.csv").exists()
    branches = read(folder / "branches.csv") if branches_present else []
    metrics_present = (folder / "metrics.csv").exists()
    metrics = read(folder / "metrics.csv") if metrics_present else []
    controls_present = (folder / "controls.csv").exists()
    controls = read(folder / "controls.csv") if controls_present else []
    status = json.loads((folder / "status.json").read_text(encoding="utf-8")) \
        if (folder / "status.json").exists() else None
    state_ids = [row["state_id"] for row in states]
    hashes = {row["state_id"]: row.get("obs_hash", "") for row in states
              if row.get("status", "ok") != "not_reached"}

    invalid, bad_hash, bad_action, malformed, unknown = [], [], [], [], []
    counts = Counter()
    grouped = {}
    for index, row in enumerate(branches):
        sid = str(row.get("state_id", ""))
        if sid not in hashes:
            unknown.append(index)
            continue
        if not _truthy_valid(row.get("valid", "")) or str(row.get("stop_reason", "")).strip() == "interrupted":
            invalid.append(index)
            continue
        if row.get("obs_hash") and str(row["obs_hash"]) != str(hashes[sid]):
            bad_hash.append(index)
            continue
        try:
            seed = int(row["continuation_seed"])
            action = int(row["action"])
            flag = int(row["flag"])
        except (KeyError, TypeError, ValueError):
            malformed.append(index)
            continue
        if action not in range(7) or flag not in (0, 1):
            bad_action.append(index)
            continue
        key = (sid, seed, action)
        counts[key] += 1
        outcome = (flag, str(row.get("end_x", "")), str(row.get("steps_left_used", "")))
        grouped.setdefault(key, set()).add(outcome)

    conflict_keys = [list(key) for key, outcomes in sorted(grouped.items()) if len(outcomes) > 1]
    conflicted_groups = {(sid, seed) for sid, seed, _ in conflict_keys}
    duplicate_rows = sum(count - 1 for count in counts.values() if count > 1)
    identical_dupes = sum(count - 1 for key, count in counts.items()
                          if count > 1 and len(grouped[key]) == 1)

    # Bộ đầy đủ bảy hành động; loại cả (state_id, continuation_seed) nếu có mâu thuẫn.
    sets = {}
    for index, row in enumerate(branches):
        if index in invalid or index in bad_hash or index in bad_action or index in malformed \
                or index in unknown:
            continue
        sid, seed, action = row["state_id"], int(row["continuation_seed"]), int(row["action"])
        if (sid, seed) in conflicted_groups:
            continue
        sets.setdefault((sid, seed), {})[action] = int(row["flag"])
    complete = {key: actions for key, actions in sets.items()
                if set(actions) == set(range(7))}

    metric_rows = {row["state_id"]: row for row in metrics}
    mismatches = []
    for sid in state_ids:
        rows = [actions for (key_sid, _seed), actions in sorted(complete.items()) if key_sid == sid]
        if not rows:
            continue
        state = next(row for row in states if row["state_id"] == sid)
        y = np.array([[actions[a] for a in range(7)] for actions in rows], dtype=float)
        q = y.mean(0)
        p = np.array([float(state[f"p{i}"]) for i in range(7)])
        expected = {"sets": len(y), "q": q, "H": entropy(p), "D": float(q.max() - q.min()),
                    "R": float(q.max() - p @ q), "D_cv": cv_gap(y), "R_cv": cv_regret(y, p)}
        got = metric_rows.get(sid)
        if got is None:
            mismatches.append({"state_id": sid, "reason": "missing_metric"})
            continue
        errors = {}
        if int(got["sets"]) != expected["sets"]:
            errors["sets"] = [expected["sets"], int(got["sets"])]
        for a in range(7):
            if f"q{a}" in got and abs(float(got[f"q{a}"]) - expected["q"][a]) > 1e-7:
                errors[f"q{a}"] = [float(expected["q"][a]), float(got[f"q{a}"])]
        for key in ("H", "D", "R", "D_cv", "R_cv"):
            raw = got.get(key)
            if raw in (None, "") and key == "H":
                raw = got.get("entropy")
            if raw in (None, ""):
                continue
            if abs(float(raw) - expected[key]) > 1e-5:
                errors[key] = [expected[key], float(raw)]
        if errors:
            mismatches.append({"state_id": sid, "errors": errors})

    feature_info = None
    feature_path = folder / "features.npz"
    if feature_path.exists():
        with np.load(feature_path, allow_pickle=False) as data:
            ids = [str(value) for value in data["state_id"].tolist()]
            feats = data["features"]
            feature_info = {
                "shape": list(feats.shape),
                "dtype": str(feats.dtype),
                "rows_match_states": len(ids) == len(state_ids),
                "ids_match_states": ids == state_ids,
                "finite": bool(np.isfinite(feats).all()),
                "duplicate_obs_hashes": len(state_ids) - len(set(hashes.values())),
            }

    return {
        "folder": folder.as_posix(),
        "states": len(states),
        "branches": len(branches),
        "branches_present": branches_present,
        "metrics_present": metrics_present,
        "controls_present": controls_present,
        "complete_sets": len(complete),
        "states_with_complete_sets": len({key[0] for key in complete}),
        "duplicate_rows": duplicate_rows,
        "identical_duplicate_rows": identical_dupes,
        "conflicting_keys": conflict_keys,
        "conflicted_groups": sorted([list(group) for group in conflicted_groups]),
        "invalid_or_interrupted": len(invalid),
        "obs_hash_mismatch": len(bad_hash),
        "bad_action_or_flag": len(bad_action),
        "malformed_rows": len(malformed),
        "unknown_state_rows": len(unknown),
        "controls": len(controls),
        "status": status,
        "metric_mismatches": mismatches,
        "features": feature_info,
    }


def audit_demo_controls(result):
    folder = FOLDERS["hien_demo"]
    controls = {row["key"]: row for row in read(folder / "controls.csv")}
    expected = {"B11-01": (1979, 3538, 0), "Chi-02": (2000, 3567, 0), "Chi-21": (422, 3161, 1)}
    errors = []
    for key, target in expected.items():
        got = controls.get(key)
        if got is None:
            errors.append([key, "missing"])
            continue
        actual = tuple(int(got[k]) for k in ("steps", "end_x", "flag"))
        if actual != target:
            errors.append([key, list(actual), list(target)])
    result["demo_controls_match"] = not errors
    result["demo_control_errors"] = errors


def audit_cuc_metrics(validation_result):
    rows = read(CUC_METRICS)
    metrics = read(FOLDERS["validation_demo"] / "metrics.csv")
    by_id = {row["state_id"]: row for row in metrics}
    mismatches = []
    for row in rows:
        other = by_id.get(row["state_id"])
        if other is None:
            mismatches.append({"state_id": row["state_id"], "reason": "missing"})
            continue
        for key in ("sets", "H", "D", "R", "R_cv"):
            if row.get(key) in (None, "") or other.get(key) in (None, ""):
                continue
            if abs(float(row[key]) - float(other[key])) > 1e-5:
                mismatches.append({"state_id": row["state_id"], "field": key,
                                   "cuc": float(row[key]), "recomputed": float(other[key])})
        for a in range(7):
            key = f"q{a}"
            if row.get(key) in (None, "") or other.get(key) in (None, ""):
                continue
            if abs(float(row[key]) - float(other[key])) > 1e-7:
                mismatches.append({"state_id": row["state_id"], "field": key,
                                   "cuc": float(row[key]), "recomputed": float(other[key])})
    validation_result["cuc_metrics_mismatches"] = mismatches
    validation_result["cuc_metrics_has_D_cv"] = all(
        row.get("D_cv") not in (None, "") for row in rows)
    validation_result["validation_metrics_D_cv"] = {
        row["state_id"]: float(row["D_cv"]) for row in metrics
        if row.get("D_cv") not in (None, "")
    }


def audit_splits():
    rows = read(SPLIT_FILE)
    expected = {
        "discovery": {"count": 60, "first": 50000, "last": 50059,
                      "checkpoints": {"B11": 20, "C11": 20, "C33": 20},
                      "seeds": "4301|4302|4303|4304|4305", "supplement": "",
                      "max_branches": 70},
        "validation": {"count": 12, "first": 60000, "last": 60011,
                       "checkpoints": {"B11": 4, "C11": 4, "C33": 4},
                       "seeds": "4201|4202|4203|4204|4205",
                       "supplement": "4206|4207|4208|4209|4210", "max_branches": 140},
        "final": {"count": 28, "first": 70000, "last": 70027,
                  "checkpoints": {"B11": 7, "C11": 7, "C33": 7, "B33": 7},
                  "seeds": "4401|4402|4403|4404|4405|4406|4407|4408|4409|4410",
                  "supplement": "", "max_branches": 140},
    }
    result, errors = {}, []
    for split, spec in expected.items():
        mine = [row for row in rows if row["split"] == split]
        seeds = sorted(int(row["prefix_seed"]) for row in mine)
        counts = dict(Counter(row["checkpoint"] for row in mine))
        x1 = [float(row["x1"]) for row in mine]
        x2 = [float(row["x2"]) for row in mine]
        checks = {
            "count": len(mine) == spec["count"],
            "seeds": seeds == list(range(spec["first"], spec["last"] + 1)),
            "checkpoints": counts == spec["checkpoints"],
            "continuation_seeds": all(row["continuation_seeds"] == spec["seeds"] for row in mine),
            "supplement_seeds": all(row["supplement_seeds"] == spec["supplement"] for row in mine),
            "x1_range": all(400 <= value < 1700 for value in x1),
            "x2_range": all(1700 <= value < 2900 for value in x2),
            "max_branches": all(int(row["max_branches"]) == spec["max_branches"] for row in mine),
        }
        result[split] = {"states": len(mine), "checkpoints": counts,
                         "x1_range": [min(x1), max(x1)] if x1 else None,
                         "x2_range": [min(x2), max(x2)] if x2 else None,
                         "checks": checks}
        errors += [f"{split}:{key}" for key, ok in checks.items() if not ok]
    return {"rows": len(rows), "splits": result, "errors": errors}


def audit_label_rule():
    cuc = json.loads(Path("results/ppo-adaptive/cuc/protocol.json").read_text(encoding="utf-8"))
    val = json.loads(Path("results/ppo-validation/protocol.json").read_text(encoding="utf-8"))
    supplement = json.loads(SUPPLEMENT_FILE.read_text(encoding="utf-8"))
    primary = supplement["label"]["primary"]
    secondary = supplement["label"]["secondary"]
    version = supplement.get("version")
    return {
        "cuc_protocol_important_state": cuc["metrics"]["important_state"],
        "validation_protocol_important_state": val["metrics"]["important_state"],
        "supplement_version": version,
        "supplement_primary": primary,
        "supplement_secondary": secondary,
        "primary_rule": "D >= 0.5 - 1e-9",
        "inconsistent": (cuc["metrics"]["important_state"] != primary
                         or val["metrics"]["important_state"] != primary
                         or version != 2 or primary != "D >= 0.5"
                         or secondary != "D_cv >= 0.5"),
        "note": "Bổ sung giao thức V2 đã chốt nhãn chính D >= 0.5 (D >= 0.5 - 1e-9); "
                "D_cv >= 0.5 chỉ là chỉ báo phụ. Cả protocol.json của Cúc và validation "
                "đều dùng D >= 0.5 nên không còn mâu thuẫn; evaluate_predictions.py dùng "
                "nhãn D cho PR-AUC/top-20 và báo kèm tương quan D_cv.",
    }


def audit_predictor_artifacts():
    roots = [Path("results/ppo-adaptive"), Path("results/ppo-validation")]
    found = []
    for root in roots:
        for pattern in ("predictions.csv", "*manifest*.json", "*predictor*.json",
                        "*predictor*.pt", "*predictor*.pkl", "*predictor*.npz",
                        "*predictor*.joblib"):
            found += [path.as_posix() for path in root.rglob(pattern)
                      if path.name != "evaluate_predictions.py"]
    return sorted(set(found))


def audit_wave1_root():
    """Kiểm các tệp gốc Wave 1 và danh sách trạng thái đã loại."""
    errors = []
    supplement = json.loads(SUPPLEMENT_FILE.read_text(encoding="utf-8"))
    counts = json.loads((WAVE1 / "counts.json").read_text(encoding="utf-8"))
    excluded = read(WAVE1 / "excluded.csv")
    root_metrics = read(WAVE1 / "metrics.csv")
    summary_rows = read(WAVE1 / "split_summary.csv")

    folder_states = {split: read(WAVE1 / split / "states.csv")
                     for split in ("train", "validation", "test")}
    folder_metrics = {split: read(WAVE1 / split / "metrics.csv")
                      if (WAVE1 / split / "metrics.csv").exists() else []
                      for split in ("train", "validation", "test")}
    folder_branches = {split: read(WAVE1 / split / "branches.csv")
                       if (WAVE1 / split / "branches.csv").exists() else None
                       for split in ("train", "validation", "test")}

    expected_counts = {
        "train": {"episodes": 60, "marks": 120, "reached": 116, "branches": 4060,
                  "kept": 116, "kept_episodes": 59},
        "validation": {"episodes": 12, "marks": 24, "reached": 22, "branches": 1540,
                       "kept": 22, "kept_episodes": 11},
        "test": {"episodes": 28, "marks": 56, "reached": 55, "branches": 3850,
                 "kept": 55, "kept_episodes": 28},
    }
    if counts != expected_counts:
        errors.append("counts:khong_khop_gia_tri_khoa")

    excluded_by_split = dict(Counter(row["split"] for row in excluded))
    if len(excluded) != 7 or excluded_by_split != {"train": 4, "validation": 2, "test": 1}:
        errors.append("excluded:so_luong_theo_split")
    excluded_ids = [row["state_id"] for row in excluded]
    if len(excluded_ids) != len(set(excluded_ids)):
        errors.append("excluded:state_id_trung")
    if any(not row.get("reason", "").strip() for row in excluded):
        errors.append("excluded:thieu_ly_do")

    cross_duplicates = {}
    split_hashes = {}
    for split in ("train", "validation", "test"):
        rows = folder_states[split]
        hashes = [row.get("obs_hash", "") for row in rows]
        split_hashes[split] = set(hashes)
        if not all(hashes):
            errors.append(f"{split}:thieu_obs_hash")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_hashes[left] & split_hashes[right]
        if overlap:
            cross_duplicates[f"{left}-{right}"] = len(overlap)
            errors.append(f"obs_hash:trung_{left}_{right}")

    kept_ids = {split: {row["state_id"] for row in folder_states[split]}
                for split in ("train", "validation", "test")}
    overlap_excluded = sorted(set(excluded_ids) & set().union(*kept_ids.values()))
    if overlap_excluded:
        errors.append("excluded:trung_state_giu_lai")

    for split in ("train", "validation", "test"):
        spec = expected_counts[split]
        rows = folder_states[split]
        sample = supplement["samples"][split]
        checks = {
            "kept": len(rows) == spec["kept"],
            "reached": spec["reached"] == spec["kept"],
            "kept_episodes": len({row["episode"] for row in rows}) == spec["kept_episodes"],
            "marks": spec["marks"] == spec["episodes"] * 2
                     and spec["marks"] == spec["reached"] + excluded_by_split.get(split, 0),
            "episodes": sample["episodes"] == spec["episodes"],
            "max_states": sample["max_states"] == spec["marks"],
            "max_branches": sample["max_branches"] >= spec["branches"],
            "branches_formula": spec["branches"] == spec["kept"] * sample["min_sets"] * 7,
        }
        branches = folder_branches[split]
        if branches is not None:
            checks["branches_rows"] = len(branches) == spec["branches"]
        for key, ok in checks.items():
            if not ok:
                errors.append(f"counts:{split}:{key}")

    metrics_ids = [row["state_id"] for row in root_metrics]
    if len(metrics_ids) != len(set(metrics_ids)):
        errors.append("metrics_root:state_id_trung")
    expected_metric_ids = set().union(*(set(row["state_id"] for row in folder_metrics[split])
                                        for split in ("train", "validation")))
    metrics_set = set(metrics_ids)
    if metrics_set != expected_metric_ids or len(root_metrics) != 138:
        errors.append("metrics_root:khong_khop_train_validation")
    if metrics_set & kept_ids["test"]:
        errors.append("metrics_root:co_state_test")
    by_id = {row["state_id"]: row for row in root_metrics}
    folder_by_id = {}
    for split in ("train", "validation"):
        for row in folder_metrics[split]:
            folder_by_id[row["state_id"]] = row
    rows_match_folders = all(by_id.get(sid) == row for sid, row in folder_by_id.items())
    if not rows_match_folders:
        errors.append("metrics_root:noi_dung_khac_thu_muc")

    primary_counts = {}
    secondary_counts = {}
    for split in ("train", "validation"):
        rows = folder_metrics[split]
        primary_counts[split] = sum(_primary_positive(row["D"]) for row in rows)
        secondary_counts[split] = sum(_primary_positive(row["D_cv"]) for row in rows)

    summary_map = {row["split"]: row for row in summary_rows}
    summary_errors = []
    if set(summary_map) != {"train", "validation"} or len(summary_rows) != 2:
        summary_errors.append({"split": None, "error": "sai_tap_split"})
    for split in ("train", "validation"):
        got = summary_map.get(split)
        if got is None:
            continue
        states = folder_states[split]
        important = primary_counts[split]
        other = len(states) - important
        expected = {
            "episodes": len({row["episode"] for row in states}),
            "states": len(states),
            "important": important,
            "other": other,
            "important_by_D_cv": secondary_counts[split],
            "min_sets": supplement["samples"][split]["min_sets"],
            "needed_per_class": supplement["minimum_per_class"][split],
            "enough": int(min(important, other) >= supplement["minimum_per_class"][split]),
        }
        for key, value in expected.items():
            if int(got.get(key, "")) != value:
                summary_errors.append({"split": split, "field": key,
                                       "expected": value, "got": got.get(key)})
    if summary_errors:
        errors.append("split_summary:khong_khop")

    validation_original = WAVE1 / "validation" / "branches_original.csv"
    original_info = None
    if validation_original.exists():
        original_rows = read(validation_original)
        seeds = sorted({int(row["continuation_seed"]) for row in original_rows})
        original_info = {
            "rows": len(original_rows),
            "seeds": seeds,
            "expected_rows": len(folder_states["validation"]) * 5 * 7,
            "ok": len(original_rows) == len(folder_states["validation"]) * 5 * 7
                  and seeds == [4201, 4202, 4203, 4204, 4205],
        }
        if not original_info["ok"]:
            errors.append("validation:branches_original_khong_khop")

    test_branches = (WAVE1 / "test" / "branches.csv").exists()
    test_metrics = (WAVE1 / "test" / "metrics.csv").exists()
    root_has_test = bool(metrics_set & kept_ids["test"])
    if test_branches or test_metrics or root_has_test:
        errors.append("test:nhan_hoac_nhanh_khong_an")

    return {
        "counts": counts,
        "counts_expected": expected_counts,
        "excluded_rows": len(excluded),
        "excluded_by_split": excluded_by_split,
        "excluded_ids": excluded_ids,
        "excluded_overlap_kept": overlap_excluded,
        "cross_split_obs_hash_duplicates": cross_duplicates,
        "metrics_rows": len(root_metrics),
        "metrics_rows_match_folders": rows_match_folders,
        "metrics_split_counts": dict(Counter(row["split"] for row in root_metrics)),
        "metrics_has_test_ids": root_has_test,
        "primary_label": "D >= 0.5",
        "primary_rule": "D >= 0.5 - 1e-9",
        "primary_positive_counts": primary_counts,
        "secondary_positive_counts_D_cv": secondary_counts,
        "split_summary_errors": summary_errors,
        "validation_branches_original": original_info,
        "test_labels_private": {
            "test_branches_present": test_branches,
            "test_metrics_present": test_metrics,
            "root_metrics_has_test_ids": root_has_test,
            "test_branch_count_declared": expected_counts["test"]["branches"],
        },
        "errors": errors,
    }


def aux_summary(name, states, branches, **kwargs):
    targets = branch_aux_targets(states, branches, **kwargs)
    return {
        "name": name,
        "states": targets["state_ids"],
        "skipped": targets["skipped"],
        "sets": targets["sets"].tolist(),
        "D": targets["D"].tolist(),
        "D_cv": targets["D_cv"].tolist(),
        "weights": targets["weights"].tolist(),
        "target_probs": targets["target_probs"].tolist(),
        "weight_metric": kwargs.get("weight_metric", "D"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = {
        "folders": {name: audit_folder(name, folder) for name, folder in FOLDERS.items()},
        "splits": audit_splits(),
        "label_rule": audit_label_rule(),
        "predictor_artifacts_found": audit_predictor_artifacts(),
        "wave1_root": audit_wave1_root(),
    }
    audit_demo_controls(result)
    audit_cuc_metrics(result["folders"]["validation_demo"])

    pilot_states = read(FOLDERS["hien_pilot"] / "states.csv")
    pilot_branches = read(FOLDERS["hien_pilot"] / "branches.csv")
    train_splits = {"pilot", "train", "discovery"}
    excluded = {"B22", "B33"}
    train_states = [row for row in pilot_states
                    if row.get("split") in train_splits and row.get("checkpoint") not in excluded]
    train_ids = {row["state_id"] for row in train_states}
    train_branches = [row for row in pilot_branches if row["state_id"] in train_ids]
    train_summary_cv = aux_summary("pilot_train_D_cv", train_states, train_branches,
                                   weight_metric="D_cv")
    train_summary_d = aux_summary("pilot_train_D", train_states, train_branches,
                                  weight_metric="D")
    result["aux_targets_real_pilot_train"] = {
        "filter": {"splits": sorted(train_splits), "exclude_checkpoints": sorted(excluded),
                   "states_included": len(train_states), "branches_included": len(train_branches)},
        "contains_b22": any(str(sid).startswith("B22") for sid in train_summary_cv["states"]),
        "primary_metric": "D",
        "D_cv": train_summary_cv,
        "D": train_summary_d,
    }
    b22_states = [row for row in pilot_states if row.get("checkpoint") == "B22"]
    b22_ids = {row["state_id"] for row in b22_states}
    b22_branches = [row for row in pilot_branches if row["state_id"] in b22_ids]
    result["aux_targets_real_pilot_b22_holdout"] = aux_summary(
        "pilot_b22_holdout_D_cv", b22_states, b22_branches, weight_metric="D_cv")
    result["aux_targets_real_demo"] = {
        "D_cv": aux_summary("demo_D_cv", read(FOLDERS["hien_demo"] / "states.csv"),
                            read(FOLDERS["hien_demo"] / "branches.csv"), weight_metric="D_cv"),
        "D": aux_summary("demo_D", read(FOLDERS["hien_demo"] / "states.csv"),
                         read(FOLDERS["hien_demo"] / "branches.csv"), weight_metric="D"),
    }

    wave1_train_states = read(WAVE1 / "train" / "states.csv")
    wave1_train_branches = read(WAVE1 / "train" / "branches.csv")
    wave1_train_keep = {
        row["state_id"] for row in wave1_train_states
        if row.get("split") == "train" and row.get("checkpoint") not in excluded
    }
    wave1_train_for_aux = [row for row in wave1_train_states
                           if row["state_id"] in wave1_train_keep]
    wave1_train_branches = [row for row in wave1_train_branches
                            if row["state_id"] in wave1_train_keep]
    wave1_train_d = aux_summary("wave1_train_D", wave1_train_for_aux, wave1_train_branches,
                                min_sets=5, weight_metric="D")
    wave1_train_cv = aux_summary("wave1_train_D_cv", wave1_train_for_aux, wave1_train_branches,
                                 min_sets=5, weight_metric="D_cv")
    result["aux_targets_wave1_train"] = {
        "filter": {"splits": ["train"], "exclude_checkpoints": sorted(excluded),
                   "min_sets": 5, "states_included": len(wave1_train_for_aux),
                   "branches_included": len(wave1_train_branches)},
        "contains_protected": any(
            str(sid).startswith(("B22", "B33"))
            for sid in wave1_train_d["states"] + wave1_train_cv["states"]),
        "primary_metric": "D",
        "D": wave1_train_d,
        "D_cv": wave1_train_cv,
    }

    wave1_val_states = read(WAVE1 / "validation" / "states.csv")
    wave1_val_branches = read(WAVE1 / "validation" / "branches.csv")
    result["aux_targets_wave1_validation_audit_only"] = {
        "filter": {"splits": ["validation"], "min_sets": 10,
                   "states_included": len(wave1_val_states),
                   "branches_included": len(wave1_val_branches),
                   "used_for_training": False},
        "primary_metric": "D",
        "D": aux_summary("wave1_validation_D", wave1_val_states, wave1_val_branches,
                         min_sets=10, weight_metric="D"),
        "D_cv": aux_summary("wave1_validation_D_cv", wave1_val_states, wave1_val_branches,
                            min_sets=10, weight_metric="D_cv"),
    }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
