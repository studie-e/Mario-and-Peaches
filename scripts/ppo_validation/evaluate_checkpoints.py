"""Chấm cuối các checkpoint PPO của Chi, Hiền hoặc Linh trên seed giữ riêng, so theo cặp cùng seed train.

    python -m scripts.ppo_validation.evaluate_checkpoints --runs runs.csv --out <thư mục> --baseline ppo-goc

`runs.csv` cần cột arm, train_seed, checkpoint, train_steps, extra_steps. extra_steps là bước phân nhánh, phát lại
và validation dùng để lựa chọn. Bộ chấm là `mario_ppo.evaluate` nguyên bản. Mọi bản trong tệp đều vào bảng.

Vòng 3 của Chi theo `round3_holdout.json` đã khóa, đọc thẳng output Kaggle của Chi:

    python -m scripts.ppo_validation.evaluate_checkpoints --chi-output <thư mục output của Chi> --out <thư mục>
"""
import argparse
import json
from pathlib import Path

from scripts.ppo_validation.bayesian_search import run_commands
from scripts.ppo_validation.decision_metrics import read, wilson, write
from scripts.ppo_validation.experiment_protocol import ROOT, code_digest, digest, load, verify_code

HOLDOUT = "round3_holdout.json"


def load_holdout(root, plan):
    """Giao thức chấm độc lập vòng 3. Dừng nếu giao thức của Chi hay seed chấm đã đổi."""
    lock = json.loads((Path(root) / HOLDOUT).read_text(encoding="utf-8"))
    chi = lock["chi_protocol"]
    if code_digest(chi["path"]) != chi["sha256_lf"]:
        raise ValueError(f"{chi['path']} khác bản đã khóa trong {HOLDOUT}")
    e, final = lock["evaluation"], plan["final_eval"]
    if (e["eval_seeds"], e["episodes"]) != (final["eval_seeds"], final["episodes"]):
        raise ValueError("Seed chấm của vòng 3 khác protocol.json")
    return lock


def runs_from_chi(folder, lock):
    """Dựng danh sách checkpoint từ kaggle-run.json của Chi. Đủ đúng 15 bản, SHA-256 và global_step phải khớp."""
    c = lock["checkpoints"]
    runs = {}
    for record_path in sorted(Path(folder).rglob("kaggle-run.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        key = record["variant"], int(record["train_seed"])
        checkpoint = record_path.parent / "checkpoints" / f"step_{c['global_step']:09d}.pt"
        if key in runs:
            raise ValueError(f"Hai checkpoint cho {key}. Chỉ Add Input một output của Chi.")
        if int(record["global_step"]) != c["global_step"] or not checkpoint.is_file():
            raise ValueError(f"{record_path}: thiếu checkpoint bước {c['global_step']}")
        if digest(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"{checkpoint}: SHA-256 khác kaggle-run.json")
        runs[key] = dict(arm=key[0], train_seed=key[1], checkpoint=checkpoint, train_steps=c["global_step"], extra_steps=0)
    expected = {(a, s) for a in c["arms"] for s in c["train_seeds"]}
    if set(runs) != expected:
        raise ValueError(f"Cần đúng {len(expected)} checkpoint. Thiếu {sorted(expected - set(runs))}, "
                         f"thừa {sorted(set(runs) - expected)}")
    return [runs[a, s] for a in c["arms"] for s in c["train_seeds"]]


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


def table(rows, baseline, pairs=None):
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
    pairs = pairs or [(arm, baseline) for arm in arms if arm != baseline]
    lines += ["", "| Chênh lệch số cờ, cùng seed train | " + " | ".join(str(s) for s in seeds) + " | Số cặp | Chênh dương |",
              "|---|" + "---:|" * (len(seeds) + 2)]
    for a, b in pairs:
        gaps = [cell[a, s]["wins"] - cell[b, s]["wins"] if (a, s) in cell and (b, s) in cell else None for s in seeds]
        have = [g for g in gaps if g is not None]
        lines.append(f"| {a} trừ {b} | " + " | ".join("-" if g is None else f"{g:+d}" for g in gaps)
                     + f" | {len(have)} | {sum(g > 0 for g in have)}/{len(have)} |")
    lines += ["", "Khoảng Wilson chỉ phản ánh số lượt chơi, chưa gồm biến động giữa các seed train. Kết luận dựa vào bảng chênh lệch."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path)
    source.add_argument("--chi-output", type=Path, help="output Kaggle vòng 3 của Chi, chấm theo round3_holdout.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", help="bắt buộc với --runs")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    plan = load(args.root)
    verify_code(plan)
    if args.chi_output:
        lock = load_holdout(args.root, plan)
        runs, baseline, pairs = runs_from_chi(args.chi_output, lock), lock["comparisons"][0][1], lock["comparisons"]
    elif args.baseline:
        runs, baseline, pairs = read(args.runs), args.baseline, None
    else:
        parser.error("--runs cần --baseline")
    rows = score(runs, args.out, plan)
    write(args.out / "final_scores.csv", rows)
    text = table(rows, baseline, pairs)
    (args.out / "RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
