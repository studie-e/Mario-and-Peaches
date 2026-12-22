"""Describe the frozen V2 predictor on public validation and A11/A33 data.

This is a post-test diagnostic. It does not fit a model or read Wave 1 test labels.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
WAVE2 = ROOT / "results/ppo-adaptive/hien-v2/wave2"
OUTPUT = ROOT / "results/ppo-adaptive/hien-v2/wave1/linh/post_test_analysis.json"
SOURCES = {
    "validation": (WAVE2 / "opportunity.csv", "u"),
    "A11": (WAVE2 / "results/A11.csv", "score"),
    "A33": (WAVE2 / "results/A33.csv", "score"),
}


def summarize(path: Path, score_column: str) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["state_id"] for row in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate state IDs in {path}")

    scores = np.asarray([float(row[score_column]) for row in rows])
    d = np.asarray([float(row["D"]) for row in rows])
    r = np.asarray([float(row["R"]) for row in rows])
    r_cv = np.asarray([float(row["R_cv"]) for row in rows])
    labels = np.asarray([int(row["label"]) for row in rows])
    if not all(np.isfinite(values).all() for values in (scores, d, r, r_cv)):
        raise ValueError(f"Nonfinite value in {path}")
    if np.any((scores < 0) | (scores > 1)) or np.any(labels != (d >= 0.5 - 1e-9)):
        raise ValueError(f"Score or D label mismatch in {path}")

    beta = 0.003 + 0.027 * scores
    high = beta > 0.01
    positive = labels == 1
    return {
        "states": len(rows),
        "important_by_D": int(positive.sum()),
        "spearman_u_D": float(spearmanr(scores, d).statistic),
        "spearman_u_R": float(spearmanr(scores, r).statistic),
        "spearman_u_R_cv": float(spearmanr(scores, r_cv).statistic),
        "beta_mean": float(beta.mean()),
        "beta_above_fixed_0_01": int(high.sum()),
        "important_among_beta_above_fixed_0_01": int(labels[high].sum()),
        "important_R_max": float(r[positive].max()) if positive.any() else None,
        "important_R_cv_max": float(r_cv[positive].max()) if positive.any() else None,
        "top_u": [
            {"state_id": rows[i]["state_id"], "u": float(scores[i]),
             "D": float(d[i]), "R": float(r[i]), "R_cv": float(r_cv[i])}
            for i in np.argsort(-scores, kind="stable")[:3]
        ],
    }


def main() -> None:
    result = {
        "kind": "post_test_descriptive_diagnostic",
        "frozen_model_sha256": "15eec777c2d1477ed40c67f471dbc72951bee2dff39ceec2c753497ac08c7a7c",
        "wave1_test_labels_read": False,
        "datasets": {
            name: {"source": path.relative_to(ROOT).as_posix(), **summarize(path, score_column)}
            for name, (path, score_column) in SOURCES.items()
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"states": data["states"], "important_by_D": data["important_by_D"]}
                      for name, data in result["datasets"].items()}))


if __name__ == "__main__":
    main()
