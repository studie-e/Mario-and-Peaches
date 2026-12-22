"""Render the holdout2 PR-AUC comparison for slide 9.

Numbers come from results/ppo-validation/holdout2/RESULTS.md, primary D >= 0.5
label, all 92 states. Intervals are 95% stratified bootstrap by source episode.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "figures/slide-09-prauc.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 21,
    "axes.unicode_minus": False,
})

CREAM = "#FBF7EF"
INK = "#352A27"
MUTED = "#6B625B"
GRID = "#DDD4C8"
ORANGE = "#BE5428"
BLUE = "#2B5E83"
LIGHT_BLUE = "#6A93AD"

rows = [
    ("Entropy thấp", "Quy tắc không train", 0.381, 0.249, 0.590, ORANGE),
    ("MLP · 116 trạng thái", "Dữ liệu cũ", 0.284, 0.152, 0.490, BLUE),
    ("MLP · 226 trạng thái", "Dữ liệu cũ + mới", 0.250, 0.148, 0.409, LIGHT_BLUE),
]

fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=CREAM)
ax = fig.add_axes([0.32, 0.255, 0.54, 0.54], facecolor=CREAM)

ax.set_xlim(0, 0.70)
ax.set_ylim(0.45, 3.65)
ax.set_yticks([])
ax.xaxis.set_major_locator(MultipleLocator(0.1))
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}".replace(".", ",")))
ax.tick_params(axis="x", labelsize=19, colors=MUTED, length=0, pad=11)
ax.grid(axis="x", color=GRID, linewidth=1.2, zorder=0)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.axvline(17 / 92, ymin=0.05, ymax=0.92, color=MUTED,
           linestyle=(0, (5, 5)), linewidth=2, alpha=0.8, zorder=1)
ax.text(17 / 92 + 0.008, 3.48, "Tỷ lệ dương 17/92 ≈ 0,185",
        color=MUTED, fontsize=17, va="center")

for y, (label, detail, score, low, high, color) in zip((3, 2, 1), rows):
    ax.plot([low, high], [y, y], color=color, linewidth=9,
            alpha=0.35, solid_capstyle="round", zorder=2)
    ax.plot([low, low], [y - 0.11, y + 0.11], color=color,
            linewidth=3, zorder=3)
    ax.plot([high, high], [y - 0.11, y + 0.11], color=color,
            linewidth=3, zorder=3)
    ax.scatter([score], [y], s=440, color=color, edgecolor=CREAM,
               linewidth=2.5, zorder=4)
    ax.text(-0.025, y + 0.09, label, ha="right", va="center",
            color=INK, weight="bold", fontsize=21, clip_on=False)
    ax.text(-0.025, y - 0.22, detail, ha="right", va="center",
            color=MUTED, fontsize=16, clip_on=False)
    ax.text(0.72, y, f"{score:.3f}".replace(".", ","),
            ha="right", va="center", color=color, fontsize=26,
            weight="bold", clip_on=False)

fig.text(0.08, 0.90, "PR-AUC trên tập giữ riêng", color=INK,
         fontsize=32, weight="bold")
fig.text(0.08, 0.855, "92 trạng thái · 47 lượt chơi gốc · 8 checkpoint",
         color=MUTED, fontsize=20)
fig.text(0.875, 0.855, "Cao hơn là tốt hơn →", color=ORANGE,
         fontsize=19, weight="bold", ha="right")
fig.text(0.08, 0.12,
         "Thêm dữ liệu: −0,035 PR-AUC   ·   KTC 95% [−0,163; +0,055]   ·   chưa kết luận được",
         color=INK, fontsize=18, weight="bold")
fig.text(0.08, 0.07,
         "Chấm mù một lần; khoảng 95% bootstrap theo lượt chơi gốc, phân tầng checkpoint.",
         color=MUTED, fontsize=15)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=150, transparent=False)
plt.close(fig)
print(OUTPUT)
