"""Render readable report figures from the recorded training logs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.titlesize": 14, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

METRICS = [
    ("ep_return", "Lợi tức train"), ("x_pos", "Vị trí x"),
    ("flag_rate", "Tỷ lệ chạm cờ"), ("entropy", "Entropy"),
    ("approx_kl", "KL xấp xỉ"), ("clipfrac", "Tỷ lệ cắt PPO"),
]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return {int(row["global_step"]): row for row in csv.DictReader(stream)}


def draw(ax, data, key, label, color, smooth=10):
    xs = sorted(data)
    ys = [float(data[x][key]) for x in xs]
    if smooth > 1:
        ys = [sum(ys[max(0, i-smooth+1):i+1]) /
              len(ys[max(0, i-smooth+1):i+1]) for i in range(len(ys))]
    ax.plot([x / 1e6 for x in xs], ys, label=label, color=color, lw=1.45)


def finish(fig, axes, filename, legend=True):
    for ax, (_, title) in zip(axes.flat, METRICS):
        ax.set(title=title, xlabel="Triệu bước")
        ax.grid(alpha=0.18)
    if legend:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels),
                   frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.13))
    fig.savefig(OUT / filename, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


gamma_data = [
    (ROOT / "runs/1-1/hien-gamma09-seed1-3m/progress.csv", "γ 0,90 · Hiền", "#126eae"),
    (ROOT / "runs/1-1/linh/gamma09-seed2-3m-16env/progress.csv", "γ 0,90 · Linh", "#e18723"),
    (ROOT / "runs/1-1/gamma099-seed1-3m/progress.csv", "γ 0,99 · Cúc", "#348a4f"),
    (ROOT / "runs/1-1/chi/gamma099-seed2-3m/progress.csv", "γ 0,99 · Chi", "#bb4051"),
]
fig, axes = plt.subplots(3, 2, figsize=(9.2, 5.3), layout="constrained")
for path, label, color in gamma_data:
    data = read(path)
    for ax, (key, _) in zip(axes.flat, METRICS):
        draw(ax, data, key, label, color)
finish(fig, axes, "gamma-six-metrics.png")

data = read(ROOT / "runs/1-4/chi/progress.csv")
fig, axes = plt.subplots(3, 2, figsize=(9.2, 5.3), layout="constrained")
for ax, (key, _) in zip(axes.flat, METRICS):
    draw(ax, data, key, "1-4 · Chi", "#126eae")
finish(fig, axes, "duong-cong-1-4-chi.png", legend=False)

segments = [
    ("runs/2-4/hien-transfer-seed1-1m", 1_003_520),
    ("runs/2-4/hien-resume-seed1-3m", 1_503_232),
    ("runs/2-4/hien-resume-seed1-3m-part2", 3_002_368),
]
rows = {}
for run, stop in segments:
    rows.update({step: row for step, row in read(ROOT / run / "progress.csv").items()
                 if step <= stop})
fig, axes = plt.subplots(3, 2, figsize=(9.2, 5.3), layout="constrained")
for ax, (key, _) in zip(axes.flat, METRICS):
    draw(ax, rows, key, "2-4 · Hiền", "#126eae")
    ax.axvline(1.00352, color="#b56a17", ls="--", lw=0.9)
    ax.axvline(1.503232, color="#8a8c91", ls=":", lw=0.9)
finish(fig, axes, "2-4-duong-cong.png", legend=False)

fig, axes = plt.subplots(2, 2, figsize=(9.2, 4.8), layout="constrained")
transfer_metrics = [METRICS[i] for i in (0, 2, 3, 4)]
for run, label, color in [
    ("runs/1-4/cuc-chuyen-giao-g099-seed1-2m", "Chuyển giao", "#126eae"),
    ("runs/1-4/cuc-tu-dau-g099-seed1-2m", "Từ đầu", "#b56a17"),
]:
    data = read(ROOT / run / "progress.csv")
    for ax, (key, _) in zip(axes.flat, transfer_metrics):
        draw(ax, data, key, label, color)
for ax, (_, title) in zip(axes.flat, transfer_metrics):
    ax.set(title=title, xlabel="Triệu bước")
    ax.grid(alpha=0.18)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2,
           frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.05))
fig.savefig(OUT / "chuyen-giao-2m.png", dpi=220,
            bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Rendered four report figures")
