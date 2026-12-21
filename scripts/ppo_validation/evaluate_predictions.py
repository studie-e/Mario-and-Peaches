"""Chấm mô hình dự đoán trạng thái quan trọng trên lượt giữ riêng. Chỉ cần NumPy.

    python -m scripts.ppo_validation.evaluate_predictions --predictions predictions.csv --metrics metrics.csv

`predictions.csv` của Linh cần cột state_id, split, model, score. Điểm cao nghĩa là quan trọng hơn. Thêm cột predicted_D
(0 đến 1) nếu muốn chấm sai số dự đoán D. Nhãn thật là D >= 0,5 trong `metrics.csv`, không lấy từ tệp dự đoán.
Tương quan với D_cv được báo kèm. Chỉ mở split `test` một lần.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ppo_validation.decision_metrics import cluster_interval, is_important, read, spearman, write
from scripts.ppo_validation.experiment_protocol import PROTOCOL, ROOT, load

MIN_EPISODES = 10
UNSEEN = {PROTOCOL["splits"]["final"]["holdout_checkpoint"]}


def average_precision(label, score):
    """PR-AUC dạng average precision. Các điểm bằng nhau được tính chung một ngưỡng."""
    label, score = np.asarray(label, float), np.asarray(score, float)
    if label.sum() == 0:
        return float("nan")
    total, previous = 0.0, 0.0
    for t in np.unique(score)[::-1]:
        chosen = score >= t
        recall = label[chosen].sum() / label.sum()
        total += (recall - previous) * label[chosen].mean()
        previous = recall
    return float(total)


def top_share(label, score, share=.2):
    """Tỷ lệ trạng thái quan trọng trong 20% điểm cao nhất. Hòa ở ngưỡng thì lấy kỳ vọng."""
    label, score = np.asarray(label, float), np.asarray(score, float)
    k = max(1, round(share * len(score)))
    cut = np.sort(score)[-k]
    above, tied = score > cut, score == cut
    return float((label[above].sum() + (k - above.sum()) * label[tied].mean()) / k)


def groups(truth):
    """Ở test, báo riêng checkpoint đã gặp và B33 chưa gặp khi train."""
    out = {"tất cả": truth}
    unseen = {k: m for k, m in truth.items() if m["checkpoint"] in UNSEEN}
    if unseen and len(unseen) < len(truth):
        out["checkpoint đã gặp"] = {k: m for k, m in truth.items() if k not in unseen}
        out["checkpoint chưa gặp"] = unseen
    return out


def evaluate(predictions, metrics, split, threshold, n_boot=2000):
    everything = {m["state_id"]: m for m in metrics if m["split"] == split}
    if not everything:
        raise ValueError(f"metrics.csv không có trạng thái thuộc split {split}")
    models, gaps, unlabelled = {}, {}, set()
    for row in predictions:
        if row["split"] != split:
            continue
        key, name = row["state_id"], row["model"]
        if key not in everything:
            unlabelled.add(key)  # đã bị loại vì trùng ảnh hoặc thiếu bộ, xem excluded.csv
            continue
        scores = models.setdefault(name, {})
        if key in scores:
            raise ValueError(f"Trùng dự đoán {name} {key}")
        scores[key] = float(row["score"])
        if row.get("predicted_D") not in (None, ""):
            gaps.setdefault(name, {})[key] = float(row["predicted_D"])
    for name, scores in models.items():
        if set(scores) != set(everything) or len(gaps.get(name, scores)) != len(scores):
            raise ValueError(f"{name} thiếu điểm hoặc predicted_D ở một số trạng thái, có {len(scores)}/{len(everything)}")
    # Các mốc phải vượt. Chọn ngẫu nhiên và dự đoán hằng có cùng kỳ vọng.
    constant = "hằng hoặc ngẫu nhiên"
    models = {constant: dict.fromkeys(everything, 0.0),
              "entropy cao": {k: float(m["H"]) for k, m in everything.items()},
              "entropy thấp": {k: -float(m["H"]) for k, m in everything.items()}, **models}
    train = [float(m["D"]) for m in metrics if m["split"] == "train"]
    if train:
        gaps[constant] = dict.fromkeys(everything, float(np.mean(train)))
    rows = []
    for group, truth in groups(everything).items():
        important = [is_important(m["D"], threshold) for m in truth.values()]
        episodes = {m["episode"] for m in truth.values()}
        enough = 0 < sum(important) < len(important) and len(episodes) >= MIN_EPISODES
        for name, scores in models.items():
            joined = [dict(episode=m["episode"], D=float(m["D"]), D_cv=float(m["D_cv"]), score=scores[k],
                           label=is_important(m["D"], threshold), guess=gaps.get(name, {}).get(k)) for k, m in truth.items()]
            row = dict(model=name, split=split, group=group, states=len(joined), episodes=len(episodes),
                       important=sum(important), conclusive=int(enough), unlabelled_predictions=len(unlabelled))
            functions = {
                "pr_auc": lambda s: average_precision([r["label"] for r in s], [r["score"] for r in s]),
                "top20": lambda s: top_share([r["label"] for r in s], [r["score"] for r in s]),
                "spearman_D": lambda s: spearman([r["score"] for r in s], [r["D"] for r in s]),
                "spearman_D_cv": lambda s: spearman([r["score"] for r in s], [r["D_cv"] for r in s]),
            }
            if name in gaps:
                functions["mae_D"] = lambda s: float(np.mean([abs(r["guess"] - r["D"]) for r in s]))
            for key, function in functions.items():
                row[key] = function(joined)
                row[key + "_low"], row[key + "_high"] = cluster_interval(joined, function, n_boot)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    threshold = float(load(args.root)["metrics"]["important_state"].split(">=")[1])
    rows = evaluate(read(args.predictions), read(args.metrics), args.split, threshold)
    out = args.predictions.with_name(f"prediction_scores_{args.split}.csv")
    if args.split == "test" and out.exists():
        raise FileExistsError(f"{out}: tập test chỉ mở một lần")
    write(out, rows)
    print(json.dumps(rows, indent=1, ensure_ascii=False))
    for group in sorted({r["group"] for r in rows if not r["conclusive"]}):
        print(f"THIẾU DỮ LIỆU ở nhóm {group}: chỉ có một lớp hoặc ít hơn {MIN_EPISODES} lượt độc lập. Không kết luận mô hình nào hơn.")


if __name__ == "__main__":
    main()
