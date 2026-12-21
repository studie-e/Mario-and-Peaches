"""Tổng hợp các lượt đủ ba seed đánh giá và so sánh theo cặp seed train."""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from scripts.ppo_suite import ROOT, FINAL, read_csv, digest
from scripts.replay_4_2 import write_csv


def learning(progress):
    # Trung bình trượt tối đa 100 lượt. Mỗi dòng đại diện cho rollout vừa kết thúc.
    curve = np.array([float(r["flag_rate"]) for r in progress])
    steps = np.array([int(r["global_step"]) for r in progress])
    area = float(np.dot(curve, np.diff(steps, prepend=0)) / steps[-1])
    reached = steps[curve >= .8]
    return area, int(reached[0]) if len(reached) else None


def summarize(run, evaluations):
    cfg = OmegaConf.load(run / "config.yaml")
    episodes = read_csv(run / "episodes.csv")
    rewards = read_csv(run / "reward_stats.csv")
    steps = sum(int(r["steps"]) for r in rewards)
    area, threshold = learning(read_csv(run / "progress.csv"))
    n = len(episodes)
    won = [int(r["global_step"]) for r in episodes if int(r["flag_get"])]
    xs = [x for data in evaluations for x in data["x_pos"]]
    wins = [round(data["flag_rate"] * data["episodes"]) for data in evaluations]
    row = dict(run=run.name, train_seed=cfg.seed, gae_gamma=cfg.algo.gamma, norm_gamma=cfg.env.gamma,
               **{f"wins_{d['seed']}": w for d, w in zip(evaluations, wins)},
               wins=sum(wins), eval_n=len(xs), flag_rate=sum(wins)/len(xs), episodes=n,
               first_flag=min(won, default=None), first_80=threshold, auc=area,
               mean_raw_std=np.mean([float(r["raw_std"]) for r in rewards]),
               mean_normalized_std=np.mean([float(r["normalized_std"]) for r in rewards]))
    if cfg.level == "4-2":
        warp = read_csv(run / "warp_steps.csv")
        hits = sum(int(r["warp_steps"]) > 0 for r in episodes)
        row.update(arm=run.name.split("-")[2], warp_episodes=hits, warp_episode_rate=hits/n,
                   warp_step_rate=sum(int(r["warp_steps"]) for r in warp)/steps,
                   no_progress_rate=sum(r["reason"] == "no_progress" for r in episodes)/n,
                   truncation_rate=sum(int(r["truncated"]) for r in episodes)/n,
                   reached_2700=sum(int(r["max_x"]) >= 2700 for r in episodes)/n,
                   terminal_before_2700=sum(r["reason"] == "terminal_no_flag" and
                                            int(r["max_x"]) < 2700 for r in episodes),
                   eval_end_warp=sum(3518 <= x <= 3569 for x in xs),
                   eval_end_before_2700=sum(x < 2700 for x in xs),
                   eval_end_near_2866=sum(abs(x-2866) <= 32 for x in xs),
                   withheld=sum(float(r["withheld_bonus"]) for r in rewards))
    return row


def paired(rows):
    groups = {(r["train_seed"], r["arm"]): r for r in rows}
    for seed in sorted({k[0] for k in groups}):
        for low, high in ("AB", "BC"):
            if (seed, low) not in groups or (seed, high) not in groups:
                continue
            a, b = groups[seed, low], groups[seed, high]
            yield dict(seed=seed, pair=f"{high}-{low}",
                       **{k: b[k] - a[k] for k in ("wins", "flag_rate", "warp_episode_rate",
                              "warp_step_rate", "no_progress_rate", "reached_2700", "eval_end_warp")})


def plot_seeds(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ["flag_rate", "warp_episode_rate", "warp_step_rate"],
                              ["Lấy cờ khi chấm", "Lượt train vào warp", "Bước train ở warp"]):
        for seed, color in zip((11, 22, 33), ("#146d83", "#ce5421", "#63468f")):
            values = {r["arm"]: r[key]*100 for r in rows if r["train_seed"] == seed}
            if values:
                ax.plot(list("ABC"), [values.get(a, np.nan) for a in "ABC"], "o-",
                        color=color, label=f"Seed {seed}", lw=2)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Tỷ lệ (%)")
    axes[0].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def markdown(rows, keys, headers):
    def cell(x):
        if x is None:
            return "Chưa đạt trong 1M"
        return f"{x:.4f}" if isinstance(x, float) else str(x)
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(keys)] + [
        "| " + " | ".join(cell(row[k]) for k in keys) + " |" for row in rows]


def report(root):
    plan = json.loads((root / "protocol.json").read_text())
    arms, gamma, actions = [], [], []
    for name in plan["jobs"]:
        run = root / name
        files = [run / f"eval-{s}.json" for s in plan["eval_seeds"]]
        if not (run / "trained.json").exists() or not all(p.exists() for p in files):
            continue
        evaluations = [json.loads(p.read_text()) for p in files]
        for seed, data in zip(plan["eval_seeds"], evaluations):
            expected = np.random.default_rng(seed).integers(0, 31, size=plan["episodes"]).tolist()
            if data["noop_steps"] != expected or len(data["x_pos"]) != len(expected):
                raise ValueError(f"Không khớp NOOP {name}")
        row = summarize(run, evaluations)
        if "arm" in row:
            arms.append(row)
            if (root / "observations.npz").exists():
                from scripts.ppo_probes import action_rows
                ckpt = run / "checkpoints" / f"step_{FINAL:09d}.pt"
                cache = run / "actions.csv"
                if not cache.exists():
                    write_csv(cache, action_rows(root, name, ckpt))
                actions.extend(read_csv(cache))
        else:
            gamma.append(row)

    lines = ["# Kết quả thí nghiệm PPO của nhóm 10", "",
             f"Đã chấm đủ {len(arms)}/9 mô hình 4-2 và {len(gamma)}/8 mô hình 1-1. "
             "Mỗi mô hình có 20 lượt cho mỗi seed 2026, 123 và 731. Bảng chỉ ghi các lượt đã chấm đủ.",
             "", "## 4-2 · Ảnh hưởng của thưởng tiến độ", ""]
    pairs = list(paired(arms))
    if arms:
        write_csv(root / "summary-42.csv", arms)
        plot_seeds(arms, root / "seeds.png")
        lines += markdown(arms, ["run", "wins", "first_flag", "warp_episodes", "warp_episode_rate",
                                 "warp_step_rate", "no_progress_rate", "reached_2700", "eval_end_warp",
                                 "eval_end_before_2700", "eval_end_near_2866"],
                          ["Model", "Cờ /60", "Thắng đầu", "Lượt warp", "Tỷ lệ lượt", "Tỷ lệ bước",
                           "Cắt kẹt", "Tới 2.700", "Cuối warp /60", "Cuối <2.700", "Cuối 2.866 ±32"])
        lines += ["", "![So sánh theo seed](seeds.png)", "",
                  "Thắng đầu tính bằng bước train. Lượt warp tính khi có ít nhất một bước trong dải. "
                  "Tỷ lệ theo lượt dùng lượt train đã xong. Tỷ lệ theo bước tính cả lượt dở. "
                  "Ba cột cuối chỉ xét x khi chấm, không suy nguyên nhân chết từ x.", ""]
    if actions:
        write_csv(root / "actions-all.csv", actions)
    if pairs:
        write_csv(root / "paired.csv", pairs)
        lines += markdown(pairs, ["seed", "pair", "wins", "flag_rate", "warp_episode_rate",
                                  "warp_step_rate", "no_progress_rate", "eval_end_warp"],
                          ["Seed", "Cặp", "Δ cờ", "Δ tỷ lệ cờ", "Δ lượt warp", "Δ bước warp",
                           "Δ cắt kẹt", "Δ cuối warp"])
    if len(arms) == 9:
        lines += ["", "### Kết luận theo từng đối chứng", ""]
        for label in ("B-A", "C-B"):
            diffs = [p for p in pairs if p["pair"] == label]
            changes = [p["wins"] for p in diffs]
            warp = [p["warp_episode_rate"] for p in diffs]
            verdict = ("tăng ở cả ba seed" if min(changes) > 0 else "giảm ở cả ba seed" if max(changes) < 0
                       else "bằng nhau ở cả ba seed" if not any(changes) else "chưa cùng tăng hoặc cùng giảm ở cả ba seed")
            lines += [f"- {label} có số lượt thắng {verdict}. Chênh lệch theo seed 11, 22, 33 là "
                      f"{changes} trên 60 lượt. Chênh lệch tỷ lệ lượt vào warp trung bình là "
                      f"{100*np.mean(warp):+.2f} điểm phần trăm."]
        lines += ["", "Nếu ít lượt tới x ≥ 2.700 thì khó tách lựa chọn hai đường. "
                  "Ba seed train là ba lần học độc lập. Mọi nhóm đều có thưởng x cơ sở."]
    lines += ["", "## 1-1 · Tách hai hệ số chiết khấu", ""]
    if gamma:
        write_csv(root / "summary-gamma.csv", gamma)
        lines += markdown(gamma, ["train_seed", "gae_gamma", "norm_gamma", "auc", "first_80",
                                  "wins", "mean_raw_std", "mean_normalized_std"],
                          ["Seed", "γ GAE", "γ chuẩn hóa", "AUC", "Mốc 0,8", "Cờ /60", "SD thô", "SD chuẩn hóa"])
        lines += ["", "AUC chia tổng bước, dùng tỷ lệ thắng 100 lượt gần nhất ở cuối mỗi rollout. "
                  "Mốc 0,8 lấy từ cùng chuỗi train. SD là trung bình độ lệch chuẩn mỗi rollout.", ""]
        contrasts = []
        for a in gamma:
            for b in gamma:
                for change, fixed in (("gae_gamma", "norm_gamma"), ("norm_gamma", "gae_gamma")):
                    if a["train_seed"] == b["train_seed"] and a[fixed] == b[fixed] and a[change] < b[change]:
                        contrasts.append(dict(seed=a["train_seed"], change=change, fixed=a[fixed],
                                              delta_auc=b["auc"]-a["auc"], delta_wins=b["wins"]-a["wins"]))
        if contrasts:
            write_csv(root / "gamma-pairs.csv", contrasts)
            lines += markdown(contrasts, ["seed", "change", "fixed", "delta_auc", "delta_wins"],
                              ["Seed", "Tăng 0,90 → 0,99", "γ còn lại", "Δ AUC", "Δ cờ /60"])
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (root / "report.sha256").write_text(digest(Path(__file__)) + "  scripts/ppo_report.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    report(parser.parse_args().root)
