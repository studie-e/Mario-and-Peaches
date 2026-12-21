"""Chấm cuối các checkpoint PPO của Chi, Hiền hoặc Linh trên seed giữ riêng, so theo cặp cùng seed train.

    python -m scripts.ppo_validation.evaluate_checkpoints --runs runs.csv --out <thư mục> --baseline ppo-goc

`runs.csv` cần cột arm, train_seed, checkpoint, train_steps, extra_steps. extra_steps là bước phân nhánh, phát lại
và validation dùng để lựa chọn. Bộ chấm là `mario_ppo.evaluate` nguyên bản. Mọi bản trong tệp đều vào bảng.
"""
import argparse
import json
from pathlib import Path

from scripts.ppo_validation.bayesian_search import run_commands
from scripts.ppo_validation.decision_metrics import read, wilson, write
from scripts.ppo_validation.experiment_protocol import ROOT, digest, load, verify_code


def score(runs, out, plan):
    keys = [(r["arm"], int(r["train_seed"])) for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("Trùng (arm, train_seed)")
    final, rows = plan["final_eval"], []
    for r in runs:
        folder = out / f"{r['arm']}-s{r['train_seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        outputs = {seed: folder / f"eval-{seed}.json" for seed in final["eval_seeds"]}
        run_commands([(["-m", "mario_ppo.evaluate", "--ckpt", r["checkpoint"], "--level", plan["level"], "--episodes",
                        final["episodes"], "--seed", seed, "--out", path], folder / f"eval-{seed}.log")
                      for seed, path in outputs.items() if not path.exists()])
        data = [json.loads(p.read_text()) for p in outputs.values()]
        if any(d["checkpoint"] != str(r["checkpoint"]) for d in data):
            raise ValueError(f"{folder} chứa kết quả của checkpoint khác")
        wins = [round(d["flag_rate"] * d["episodes"]) for d in data]
        rows.append(dict(arm=r["arm"], train_seed=int(r["train_seed"]), wins=sum(wins),
                         episodes=len(wins) * final["episodes"],
                         **{f"wins_{s}": w for s, w in zip(outputs, wins)},
                         train_steps=int(r["train_steps"]), extra_steps=int(r["extra_steps"]),
                         total_steps=int(r["train_steps"]) + int(r["extra_steps"]),
                         eval_steps=sum(sum(d["steps"]) + sum(d["noop_steps"]) for d in data),
                         checkpoint_sha256=digest(r["checkpoint"])))
    return rows


def table(rows, baseline):
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    if baseline not in arms:
        raise ValueError(f"Không có nhánh gốc {baseline}")
    seeds = sorted({r["train_seed"] for r in rows})
    cell = {(r["arm"], r["train_seed"]): r for r in rows}
    lines = ["| Nhánh | " + " | ".join(f"train {s}" for s in seeds) + " | Gộp | Khoảng Wilson của lượt chơi | Tổng bước TB |",
             "|---|" + "---:|" * (len(seeds) + 3)]
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm]
        wins, n = sum(r["wins"] for r in mine), sum(r["episodes"] for r in mine)
        low, high = wilson(wins, n)
        cells = [f"{cell[arm, s]['wins']}/{cell[arm, s]['episodes']}" if (arm, s) in cell else "thiếu" for s in seeds]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {wins}/{n} | {low:.0%}–{high:.0%} "
                     f"| {sum(r['total_steps'] for r in mine) / len(mine):,.0f} |")
    lines += ["", f"| Chênh lệch cờ so với {baseline} | " + " | ".join(str(s) for s in seeds) + " | Số cặp |",
              "|---|" + "---:|" * (len(seeds) + 1)]
    for arm in arms:
        if arm == baseline:
            continue
        gaps = [cell[arm, s]["wins"] - cell[baseline, s]["wins"] if (arm, s) in cell and (baseline, s) in cell else None
                for s in seeds]
        lines.append(f"| {arm} | " + " | ".join("-" if g is None else f"{g:+d}" for g in gaps)
                     + f" | {sum(g is not None for g in gaps)} |")
    lines += ["", "Khoảng Wilson chỉ phản ánh số lượt chơi, chưa gồm biến động giữa các seed train. Kết luận dựa vào bảng chênh lệch."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    plan = load(args.root)
    verify_code(plan)
    rows = score(read(args.runs), args.out, plan)
    write(args.out / "final_scores.csv", rows)
    text = table(rows, args.baseline)
    (args.out / "RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
