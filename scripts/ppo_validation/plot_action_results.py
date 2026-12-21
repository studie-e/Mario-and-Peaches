"""Vẽ xác suất mạng chọn từng nút cạnh tỷ lệ lấy cờ khi ép nút đó.

    python -m scripts.ppo_validation.plot_action_results --data results/ppo-validation/chi21 --state Chi-21
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.ppo_validation.decision_metrics import read
from scripts.ppo_validation.experiment_protocol import ACTIONS

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def draw(state, metrics, out):
    n, y = int(metrics["sets"]), range(7)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, dpi=160)
    p = [float(state[f"p{a}"]) for a in y]
    left.barh(y, p, height=.5, color=BLUE)
    for a in y:
        text = f"{p[a]:.1%}" if p[a] >= .01 else f"{p[a]:.2%}"
        left.text(p[a] + .02, a, text.replace(".", ","), va="center", color=INK, fontsize=9)
    left.set_title("Mạng chọn nút này bao nhiêu?", loc="left", color=INK, fontsize=11)
    left.set_xlim(0, 1.15)
    q = [float(metrics[f"q{a}"]) for a in y]
    low, high = ([float(metrics[f"q{a}_{k}"]) for a in y] for k in ("low", "high"))
    right.hlines(y, low, high, color=BLUE, linewidth=2)
    right.plot(q, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5, clip_on=False, zorder=3)
    for a in y:
        right.text(1.05, a, f"{metrics[f'wins{a}']}/{n}", va="center", color=INK, fontsize=9)
    right.set_title("Ép nút này thì lấy cờ bao nhiêu? Khoảng Wilson 95%", loc="left", color=INK, fontsize=11)
    right.set_xlim(0, 1.15)
    left.set_yticks(list(y), ACTIONS)
    left.invert_yaxis()
    for ax in (left, right):
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED, labelsize=9)
        ax.tick_params(axis="y", colors=INK)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout(w_pad=3)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", required=True)
    args = parser.parse_args()
    pick = lambda name: next(r for r in read(args.data / name) if r["state_id"] == args.state)
    out = args.data / f"{args.state}-actions.png"
    draw(pick("states.csv"), pick("metrics.csv"), out)
    print(out)


if __name__ == "__main__":
    main()
