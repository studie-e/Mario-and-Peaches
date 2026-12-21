"""Chấm mô hình dự đoán trạng thái quan trọng trên lượt giữ riêng. Chỉ cần NumPy.

    python -m scripts.ppo_validation.evaluate_predictions --predictions predictions.csv --metrics metrics.csv

`predictions.csv` của Linh cần cột state_id, split, model, score. Điểm cao nghĩa là quan trọng hơn.
Nhãn thật là D_cv >= 0,5 trong `metrics.csv`, không lấy từ tệp dự đoán. Chỉ mở split `test` một lần.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ppo_validation.decision_metrics import cluster_interval, read, spearman, write
from scripts.ppo_validation.experiment_protocol import ROOT, load

MIN_EPISODES = 10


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


def evaluate(predictions, metrics, split, threshold):
    truth = {m["state_id"]: m for m in metrics if m["split"] == split}
    if not truth:
        raise ValueError(f"metrics.csv không có trạng thái thuộc split {split}")
    models = {}
    for row in predictions:
        if row["split"] != split:
            continue
        if row["state_id"] not in truth:
            raise ValueError(f"Dự đoán cho trạng thái không có nhãn: {row['state_id']}")
        scores = models.setdefault(row["model"], {})
        if row["state_id"] in scores:
            raise ValueError(f"Trùng dự đoán {row['model']} {row['state_id']}")
        scores[row["state_id"]] = float(row["score"])
    # Các mốc phải vượt. Chọn ngẫu nhiên và dự đoán hằng có cùng kỳ vọng.
    models = {"hằng hoặc ngẫu nhiên": dict.fromkeys(truth, 0.0),
              "entropy cao": {k: float(m["H"]) for k, m in truth.items()},
              "entropy thấp": {k: -float(m["H"]) for k, m in truth.items()}, **models}
    important = [float(m["D_cv"]) >= threshold for m in truth.values()]
    episodes = {m["episode"] for m in truth.values()}
    enough = 0 < sum(important) < len(important) and len(episodes) >= MIN_EPISODES
    rows = []
    for name, scores in models.items():
        if set(scores) != set(truth):
            raise ValueError(f"{name} thiếu {len(set(truth) - set(scores))} trạng thái")
        joined = [dict(episode=m["episode"], D=float(m["D_cv"]), label=float(m["D_cv"]) >= threshold, score=scores[k])
                  for k, m in truth.items()]
        row = dict(model=name, split=split, states=len(joined), episodes=len(episodes), important=sum(important),
                   conclusive=int(enough))
        for key, function in {
            "pr_auc": lambda s: average_precision([r["label"] for r in s], [r["score"] for r in s]),
            "top20": lambda s: top_share([r["label"] for r in s], [r["score"] for r in s]),
            "spearman_D_cv": lambda s: spearman([r["score"] for r in s], [r["D"] for r in s]),
        }.items():
            row[key] = function(joined)
            row[key + "_low"], row[key + "_high"] = cluster_interval(joined, function, 2000)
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
    if not rows[0]["conclusive"]:
        print(f"THIẾU DỮ LIỆU: chỉ có một lớp hoặc ít hơn {MIN_EPISODES} lượt độc lập. Không kết luận mô hình nào hơn.")


if __name__ == "__main__":
    main()
