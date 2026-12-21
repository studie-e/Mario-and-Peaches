"""Đối chiếu các lượt 4-2 với JSON gốc và trích dữ liệu cho phân tích thưởng."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model


SOURCE = Path("runs/4-2/chi")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def episode_states(reference):
    # CPU: một lần lấy mẫu Categorical 7 hành động cho mỗi bước tác tử.
    # Dùng số bước đã biết để tìm vị trí RNG đầu lượt. Đối chiếu lại sau khi chơi.
    torch.manual_seed(reference["seed"])
    probs = torch.full((1, 7), 1 / 7)
    states = []
    for length in reference["steps"]:
        states.append(torch.get_rng_state().numpy().copy())
        for _ in range(length):
            torch.multinomial(probs, 1)
    return states


def initialize():
    global model, env_config
    torch.set_num_threads(1)
    model, ck = load_model(SOURCE / "checkpoint_1m.pt")
    model.eval()
    env_config = ck["config"]["env"]
    if ck["global_step"] != 1003520 or model.policy.out_features != 7:
        raise ValueError("Sai checkpoint 4-2 hoặc tập hành động")


def replay(job):
    index, seed, noop, state, out = job
    trace = index + 1 in (2, 21)
    env = make_env("4-2", **env_config, eval_mode=True, record_frames=trace)
    rows, frames = [], {}
    warp_steps = 0
    try:
        obs, info = env.reset(seed=seed + index)
        for _ in range(noop):
            obs, _, term, trunc, info = env.step(NOOP)
            if term or trunc:
                raise ValueError("Lượt kết thúc trong khi NOOP")
        torch.set_rng_state(torch.from_numpy(state))
        for step in range(1, 3001):
            action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
            obs, reward, term, trunc, info = env.step(int(action))
            x = int(info["x_pos"])
            warp_steps += int(3518 <= x <= 3569)
            if trace:
                video = env.get_wrapper_attr("frames")
                for threshold in (2700, 2866, 3000):
                    if x >= threshold and threshold not in frames:
                        frames[threshold] = (step, video[-1])
                video.clear()
                dx, time, death, coin, enemy = info["vector_reward"]
                rows.append(dict(episode=index + 1, step=step, action=int(action), x=x,
                                 flag=int(info["flag_get"]), terminated=int(term), truncated=int(trunc),
                                 dx=dx, time=time, death=death, coin=coin, enemy=enemy, reward=reward))
            if term or trunc:
                break
        if trace:
            import imageio.v3 as iio
            write_csv(out / f"trace-{index+1}.csv", rows)
            for step_id, rgb in frames.values():
                iio.imwrite(out / f"episode-{index+1}-step-{step_id}.png", rgb)
        return dict(episode=index + 1, noop=noop, steps=step, x_pos=x,
                    flag=int(info["flag_get"]), warp_steps=warp_steps)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    ref = json.loads((SOURCE / "evaluation_100.json").read_text())
    seed = ref["seed"]
    noops = np.random.default_rng(seed).integers(0, 31, size=ref["episodes"]).tolist()
    if noops != ref["noop_steps"]:
        raise ValueError("NOOP khác JSON gốc")
    states = episode_states(ref)
    jobs = [(i, seed, noops[i], states[i], args.out) for i in range(len(noops))]
    jobs.sort(key=lambda job: job[0] not in (1, 20))
    results = []
    with mp.get_context("spawn").Pool(args.workers, initializer=initialize) as pool:
        for row in pool.imap_unordered(replay, jobs):
            i = row["episode"] - 1
            if (row["x_pos"], row["steps"]) != (ref["x_pos"][i], ref["steps"][i]):
                raise ValueError(f"Lượt {i+1} khác JSON gốc: {row}")
            results.append(row)
            if len(results) % 10 == 0:
                print(f"Khớp {len(results)} lượt", flush=True)
    results.sort(key=lambda row: row["episode"])
    wins = sum(row["flag"] for row in results)
    if wins != round(ref["flag_rate"] * ref["episodes"]):
        raise ValueError(f"Số lượt thắng khác JSON gốc: {wins}")
    write_csv(args.out / "replay.csv", results)
    print("SHA-256", hashlib.sha256((SOURCE / "checkpoint_1m.pt").read_bytes()).hexdigest())
    print("Thắng", wins, "bước trong dải warp", sum(row["warp_steps"] for row in results))


if __name__ == "__main__":
    main()
