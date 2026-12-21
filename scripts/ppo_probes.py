"""Đo xác suất trên ảnh cố định và độ nhạy với lịch sử khung hình."""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model
from mario_ppo.wrappers import ACTION_SETS
from scripts.ppo_suite import ROOT, SOURCE, read_csv
from scripts.replay_4_2 import write_csv

TRACE = Path("results/hien-4-2-replay-20261220")
LINH = Path("runs/1-4/linh/transfer-seed2-step009506816/checkpoints/step_009506816.pt")
ACTIONS = ACTION_SETS["simple"]
BUTTONS = ["right", "left", "A", "B"]
MARKS = (2700, 2866, 3000)


@torch.inference_mode()
def measure(ckpt, images):
    model, ck = load_model(ckpt)
    if ck["config"]["env"]["actions"] != "simple":
        raise ValueError("Cần cùng bộ nút")
    logits, values = model.eval()(torch.as_tensor(np.asarray(images)))
    dist = torch.distributions.Categorical(logits=logits)
    for probs, entropy, value in zip(dist.probs.tolist(), dist.entropy().tolist(), values.tolist()):
        row = dict(entropy=entropy, critic=value)
        row.update({"+".join(a): p for a, p in zip(ACTIONS, probs)})
        for button in BUTTONS:
            row["P_" + button] = sum(p for a, p in zip(ACTIONS, probs) if button in a)
        yield row


def record_42(root):
    states = []
    labels = []
    for episode in (2, 21):
        data = read_csv(TRACE / f"trace-{episode}.csv")
        noop = int(read_csv(TRACE / "replay.csv")[episode - 1]["noop"])
        env = make_env("4-2", eval_mode=True, record_frames=True)
        mark = 0
        try:
            env.reset(seed=2026 + episode - 1)
            for _ in range(noop):
                env.step(0)
            frames = env.get_wrapper_attr("frames")
            frames.clear()
            with imageio.get_writer(root / f"episode-{episode}.mp4", fps=60, codec="libx264",
                                    ffmpeg_params=["-threads", "1"]) as writer:
                for row in data:
                    obs, reward, _, _, info = env.step(int(row["action"]))
                    if info["x_pos"] != int(row["x"]) or not np.isclose(reward, float(row["reward"])):
                        raise ValueError("Lệch quỹ đạo gốc")
                    if mark < len(MARKS) and info["x_pos"] >= MARKS[mark]:
                        states.append(np.array(obs))
                        labels.append((episode, MARKS[mark], int(row["step"]), info["x_pos"]))
                        mark += 1
                    for frame in frames:
                        writer.append_data(frame)
                    frames.clear()
                    if int(row["step"]) == 510:
                        break
            if mark != len(MARKS):
                raise ValueError("Chưa tới mốc đo")
        finally:
            env.close()
    np.savez_compressed(root / "observations.npz", images=np.stack(states), labels=np.array(labels))


def action_rows(root, name, ckpt):
    with np.load(root / "observations.npz") as sample:
        return [dict(model=name, episode=int(ep), anchor=int(m), step=int(t), x=int(x), **row)
                for (ep, m, t, x), row in zip(sample["labels"], measure(ckpt, sample["images"]))]


def motion(root):
    # Lượt đầu tiên của Chi, bộ chấm 2026. Chọn trước khi xem phản ứng của hai mạng.
    model, _ = load_model(SOURCE)
    model.eval()
    env = make_env("1-4", eval_mode=True)
    try:
        obs, prev = env.reset(seed=2026)
        for _ in range(int(np.random.default_rng(2026).integers(0, 31))):
            obs, _, _, _, prev = env.step(0)
        torch.manual_seed(2026)
        samples = []
        flat_steps = 0
        for step in range(1, 3001):
            history = np.array(obs)
            action, _, _ = model.act(torch.from_numpy(history[None]))
            obs, _, term, trunc, info = env.step(int(action))
            dx = info["x_pos"] - prev["x_pos"]
            dy = info["y_pos"] - prev["y_pos"]
            buttons = ACTIONS[int(action)]
            if flat_steps >= 2 and "A" in buttons and dy >= 10:
                samples.append(("jump", step, prev["x_pos"], history))
            if flat_steps >= 2 and "A" not in buttons and dx > 0 and dy == 0:
                samples.append(("straight", step, prev["x_pos"], history))
            flat_steps = flat_steps + 1 if dx > 0 and dy == 0 else 0
            prev = info
            if term or trunc:
                break
        if not info["flag_get"] or {s[0] for s in samples} != {"jump", "straight"}:
            raise ValueError("Thiếu đoạn lấy mẫu")
    finally:
        env.close()
    rows = []
    for name, ckpt in [("Chi", SOURCE), ("Linh", LINH)]:
        for mode, indices in [("original", [0, 1, 2, 3]), ("repeat", [3, 3, 3, 3]), ("reverse", [2, 1, 0, 3])]:
            images = [s[-1][indices] for s in samples]
            for (kind, t, x, _), row in zip(samples, measure(ckpt, images)):
                rows.append(dict(model=name, sample=kind, step=t, x=x, mode=mode, **row))
    write_csv(root / "motion.csv", rows)
    overview = []
    for name in ("Chi", "Linh"):
        for kind in ("jump", "straight"):
            subset = [r for r in rows if r["model"] == name and r["sample"] == kind]
            base = [r for r in subset if r["mode"] == "original"]
            for mode in ("original", "repeat", "reverse"):
                current = [r for r in subset if r["mode"] == mode]
                metrics = {}
                for key in ("P_A", "critic"):
                    metrics[key] = np.mean([r[key] for r in current])
                    metrics["mean_abs_delta_" + key] = np.mean([abs(r[key] - b[key]) for r, b in zip(current, base)])
                overview.append(dict(model=name, sample=kind, count=len(base), mode=mode, **metrics))
    write_csv(root / "motion-summary.csv", overview)


def plot_actions(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharey=True)
    for ax, ep, route in zip(axes, (2, 21), ("Đường warp", "Đường lấy cờ")):
        subset = [row for row in rows if row["episode"] == ep]
        keys = ["+".join(a) for a in ACTIONS]
        image = ax.imshow([[row[k] for k in keys] for row in subset], vmin=0, vmax=1,
                          cmap="Blues", aspect="auto")
        ax.set_xticks(range(7), [k.replace("right", "→").replace("left", "←") for k in keys], rotation=30)
        ax.set_yticks(range(3), [str(m) for m in MARKS])
        for i, row in enumerate(subset):
            for j, key in enumerate(keys):
                ax.text(j, i, f"{row[key]:.2f}", ha="center", va="center",
                        color="white" if row[key] > .50 else "#153249", fontsize=9)
        ax.set_title(f"{route} · lượt {ep}")
    axes[0].set_ylabel("Mốc x của bộ ảnh")
    fig.colorbar(image, ax=axes, shrink=.8)
    fig.suptitle("Xác suất hành động tiếp theo trên 6 bộ ảnh cố định · Chi 4-2 tại 1M")
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    record_42(ROOT)
    rows = action_rows(ROOT, "chi-1m", Path("runs/4-2/chi/checkpoint_1m.pt"))
    write_csv(ROOT / "actions-reference.csv", rows)
    plot_actions(rows, ROOT / "actions.png")
    motion(ROOT)
