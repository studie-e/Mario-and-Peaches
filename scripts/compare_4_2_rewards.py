"""Tính thưởng A/B/C trên hai quỹ đạo do replay_4_2.py ghi, trước NormalizeReward."""
import argparse
import csv
from pathlib import Path


def score(rows, gamma=0.99):
    # Cả hai lượt đều đứng tại x=40 sau NOOP và sau bước đầu tiên.
    best_x = 40
    stalled = 0
    anchor = None
    cumulative = dict.fromkeys("ABC", 0.0)
    discounted = dict.fromkeys("ABC", 0.0)
    for row in rows:
        x, step = int(row["x"]), int(row["step"])
        terminated = bool(int(row["terminated"]))
        increase = max(x - best_x, 0)
        stalled = 0 if increase else stalled + 1
        # C chỉ giới hạn phần bonus. Mốc tiến xa nhất để xét kẹt vẫn là tọa độ thật.
        eligible = increase if increase <= 64 else 0
        capped = min(eligible, max(0, 3161 - best_x))
        best_x = max(best_x, x)
        penalty = -0.05 if stalled > 30 and not terminated else 0.0
        flag_bonus = 10.0 * int(row["flag"])
        cut = stalled >= 150 and not terminated and not int(row["truncated"])
        if anchor is None and x >= 2700:
            anchor = step
        common = float(row["reward"]) + flag_bonus + penalty
        result = dict(step=step, x=x, base=row["reward"], flag_bonus=flag_bonus,
                      stall_penalty=penalty, no_progress_cut=int(cut))
        for name, pixels in (("A", 0), ("B", eligible), ("C", capped)):
            bonus = pixels * 0.01
            reward = common + bonus
            cumulative[name] += reward
            if anchor is not None:
                discounted[name] += reward * gamma ** (step - anchor)
            result[f"progress_{name}"] = bonus
            result[f"total_{name}"] = cumulative[name]
            result[f"discounted_{name}"] = discounted[name]
        yield result
        if cut or terminated or int(row["truncated"]):
            break


def plot_scores(folder, traces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey="row", layout="constrained")
    for column, title in enumerate(["A · Không thêm thưởng x", "B · Thưởng kỷ lục x",
                                    "C · Giới hạn thưởng ở 3.161"]):
        arm = "ABC"[column]
        top, bottom = axes[:, column]
        top.set_title(title, fontsize=12, pad=12)
        for episode, label, color in [(2, "Lượt 2 · Warp", "#b74922"), (21, "Lượt 21 · Cờ", "#126581")]:
            rows = traces[episode]
            anchor = next(i for i, row in enumerate(rows) if row["x"] >= 2700)
            for ax, key, data in [(top, "total_", rows), (bottom, "discounted_", rows[anchor:])]:
                y = [row[key + arm] for row in data]
                x = range(1, len(y) + 1)
                ax.plot(x, y, color=color, label=label, lw=2)
                ax.scatter(x[-1], y[-1], color=color, s=20)
                ax.grid(axis="y", alpha=0.18)
        top.set_xlabel("Bước từ đầu lượt")
        bottom.set_xlabel("Bước từ lần đầu x ≥ 2.700")
    axes[0, 0].legend(frameon=False, loc="upper left")
    axes[0, 0].set_ylabel("Tổng thưởng tích lũy")
    axes[1, 0].set_ylabel("Tổng chiết khấu, γ = 0,99")
    fig.savefig(folder / "rewards.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    traces = {}
    for episode in (2, 21):
        with (args.folder / f"trace-{episode}.csv").open() as stream:
            rows = list(score(csv.DictReader(stream)))
        traces[episode] = rows
        with (args.folder / f"rewards-{episode}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(episode, rows[-1])
    if args.plot:
        plot_scores(args.folder, traces)


if __name__ == "__main__":
    main()
