"""Vẽ P(A) trung bình trên hai nhóm quan sát cố định của màn 1-4."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.ppo_suite import ROOT, read_csv


def plot():
    rows = read_csv(ROOT / "motion-summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.3), sharey=True)
    fig.subplots_adjust(left=.09, right=.97, top=.77, bottom=.23, wspace=.1)
    for ax, kind, title in zip(axes, ("jump", "straight"), ("Trước cú nhảy", "Chạy thẳng")):
        for i, (name, color) in enumerate([("Chi", "#116b83"), ("Linh", "#c65522")]):
            values = [r for r in rows if r["sample"] == kind and r["model"] == name]
            bars = ax.bar([j + .36*(i-.5) for j in range(3)], [100*float(r["P_A"]) for r in values],
                          width=.33, color=color, label=name)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
        ax.set_xticks(range(3), ["Đúng thứ tự", "Lặp ảnh cuối", "Đảo ba ảnh đầu"])
        ax.set_title(f"{title} · {values[0]['count']} thời điểm", fontsize=12)
        ax.set_ylim(0, 113)
        ax.grid(axis="y", alpha=.15)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Xác suất chọn tổ hợp có nút A (%)")
    fig.suptitle("Cùng thắng 100/100, hai mạng phản ứng thế nào khi mất lịch sử?", fontsize=15, y=.96)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.065),
               ncol=2, frameon=False)
    fig.text(.5,.04,"Cả hai mạng nhận cùng ảnh từ lượt đầu của Chi, seed 2026. Ảnh cuối luôn giữ nguyên.",
             ha="center", fontsize=10, color="#455965")
    fig.savefig(ROOT / "motion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
