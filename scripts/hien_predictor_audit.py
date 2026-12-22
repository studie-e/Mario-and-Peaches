"""Exploratory analysis only. No access to Wave 1 test data."""

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.linh_predictor import _score, load_dataset

WAVE = Path("results/ppo-adaptive/hien-v2/wave1/linh")
OUT = Path("results/ppo-adaptive/hien-v2/wave2")
SHA = "15eec777c2d1477ed40c67f471dbc72951bee2dff39ceec2c753497ac08c7a7c"


def logistic(dim, c):
    ops = [StandardScaler()]
    if dim:
        ops.append(PCA(n_components=dim, svd_solver="full"))
    return make_pipeline(*ops, LogisticRegression(C=c, max_iter=3000, random_state=17))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    root = WAVE / "prepared"
    states, x, _, y, _, version = load_dataset(
        root / "states.csv", root / "features.npz", root / "metrics.csv", 0.5
    )
    cp = np.array([s["checkpoint"] for s in states])
    group = np.array([s["episode"] for s in states])
    train = np.array([s["split"] == "train" for s in states])
    val = ~train
    x = x.astype(np.float64)
    path = WAVE / "fit/frozen_predictor.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Wrong frozen artifact")
    frozen = joblib.load(path)
    assert frozen["feature_version"] == version and frozen["model_name"] == "mlp"
    model = frozen["model"]
    mlp = model.predict_proba(x.astype(np.float32))[:, 1]
    with (WAVE / "fit/predictions.csv").open(encoding="utf-8") as f:
        old = {r["state_id"]: float(r["score"]) for r in csv.DictReader(f) if r["model"] == "mlp"}
    reference = np.array([old[s["state_id"]] for s in states])
    np.testing.assert_allclose(mlp, reference, atol=1e-5)
    with (WAVE.parent / "validation" / "metrics.csv").open(encoding="utf-8") as f:
        val_metrics = {r["state_id"]: r for r in csv.DictReader(f)}
    diagnostic = []
    for i in np.flatnonzero(val):
        k = states[i]["state_id"]
        row = val_metrics[k]
        diagnostic.append(
            {
                "state_id": k,
                "label": int(y[i]),
                "D": row["D"],
                "D_cv": row["D_cv"],
                "R": row["R"],
                "R_cv": row["R_cv"],
                "policy_value": row["policy_value"],
                "u": float(mlp[i]),
                "beta_if_applied": 0.003 + 0.027 * float(mlp[i]),
            }
        )
    write_csv("opportunity.csv", sorted(diagnostic, key=lambda r: -r["u"]))
    scaler, net = model.steps[0][1], model.steps[1][1]
    assert net.activation == "relu" and net.out_activation_ == "logistic"
    tmp = Path("tmp/pdfs/wave2")
    tmp.mkdir(parents=True, exist_ok=True)
    np.savez(
        tmp / "predictor.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        w1=net.coefs_[0],
        b1=net.intercepts_[0],
        w2=net.coefs_[1],
        b2=net.intercepts_[1],
        feature_version=version,
        model_sha256=SHA,
        mean_beta=0.003 + 0.027 * mlp[train].mean(),
    )
    # Choose a candidate without any validation or test labels in hyperparameter selection.
    tr = np.where(train)[0]
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=17).split(x[tr], y[tr], group[tr]))
    candidates = []
    for dim in (0, 8, 16, 32):
        for c in (0.001, 0.01, 0.1, 1.0):
            preds = np.zeros(len(tr))
            for a, b in folds:
                assert not (set(group[tr[a]]) & set(group[tr[b]]))
                pipe = logistic(dim, c).fit(x[tr[a]], y[tr[a]])
                preds[b] = pipe.predict_proba(x[tr[b]])[:, 1]
            candidates.append({"dim": dim, "C": c, "oof_ap": ap(y[tr], preds)})
    best = max(candidates, key=lambda r: r["oof_ap"])
    picked = (best["dim"], best["C"])
    scores = {"constant": np.full(len(y), y[train].mean()), "frozen_mlp": mlp}
    rate = {k: float(y[train & (cp == k)].mean()) for k in np.unique(cp)}
    scores["checkpoint_only"] = np.array([rate[k] for k in cp])
    for r in candidates:
        dim, c = r["dim"], r["C"]
        pred = logistic(dim, c).fit(x[train], y[train]).predict_proba(x)[:, 1]
        r.update(
            train_ap=ap(y[train], pred[train]),
            validation_ap=ap(y[val], pred[val]),
            selected=int((dim, c) == picked),
        )
        if r["selected"]:
            scores["train_cv_logistic"] = pred
    write_csv("pca.csv", candidates)
    results = []
    for name, pred in scores.items():
        for subset, indices in [("all", val), ("C11", val & (cp == "C11"))]:
            results.append(dict(model=name, subset=subset, **_score(y[indices], pred[indices])))
    write_csv("validation.csv", results)
    # Conditional randomization diagnostic: preserve the positive count in each
    # checkpoint. Only C11 has both labels here. This is a descriptive comparison
    # on the same validation used for selection, not a confirmatory test.
    mixed = [k for k in rate if len(np.unique(y[val & (cp == k)])) == 2]
    if mixed == ["C11"] and not y[val & (cp != "C11")].any():
        here = val & (cp == "C11")
        z = mlp[here]
        observed = float(ap(y[here], z))
        null = []
        for indices in combinations(range(len(z)), int(y[here].sum())):
            shuffled = np.zeros(len(z), dtype=int)
            shuffled[list(indices)] = 1
            null.append(float(ap(shuffled, z)))
        diag = {
            "checkpoint": "C11",
            "states": len(z),
            "positive": int(y[here].sum()),
            "observed_ap": observed,
            "assignments": len(null),
            "at_least_as_high": sum(v >= observed - 1e-12 for v in null),
            "note": "Exploratory only. Same validation used to select model. States may share an episode.",
        }
        (OUT / "within_checkpoint.json").write_text(json.dumps(diag, indent=2) + "\n")
    held = []
    for k in sorted(rate):
        pre = train & (cp != k)
        test = val & (cp == k)
        held.append(
            {
                "held_checkpoint": k,
                "train_n": int(pre.sum()),
                "train_positive": int(y[pre].sum()),
                "validation_n": int(test.sum()),
                "validation_positive": int(y[test].sum()),
                "estimable": bool(len(np.unique(y[pre])) == 2 and len(np.unique(y[test])) == 2),
            }
        )
    write_csv("holdout.csv", held)
    print("Picked on train", best, "Mean beta", 0.003 + 0.027 * mlp[train].mean())
    print(results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
