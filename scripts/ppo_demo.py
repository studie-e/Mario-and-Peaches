"""Đối chiếu wrapper thật trên vector đã ghi và tạo trang phát lại ngoại tuyến."""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from mario_ppo.env import DEFAULT_WEIGHTS
from mario_ppo.wrappers import CastleRewardShaping, ScalarizeReward
from scripts.ppo_probes import ROOT, TRACE
from scripts.ppo_suite import read_csv
from scripts.replay_4_2 import write_csv


class Trace(gym.Env):
    def __init__(self, data):
        self.data = data

    def reset(self, **kwargs):
        self.iterator = iter(self.data)
        return None, {"x_pos": 40}

    def step(self, action):
        r = next(self.iterator)
        vec = np.array([r[k] for k in ("dx", "time", "death", "coin", "enemy")], dtype=np.float32)
        return None, vec, bool(int(r["terminated"])), bool(int(r["truncated"])), dict(
            x_pos=int(r["x"]), flag_get=bool(int(r["flag"])))


def verify(episode, arm):
    trace = read_csv(TRACE / f"trace-{episode}.csv")
    ref = read_csv(TRACE / f"rewards-{episode}.csv")
    env = ScalarizeReward(CastleRewardShaping(Trace(trace), flag_bonus=10,
                          progress_bonus=0 if arm == "A" else .01, progress_cap=3161 if arm == "C" else None,
                          stall_grace_steps=30, stall_penalty=.05, max_no_progress_steps=150), DEFAULT_WEIGHTS)
    env.reset()
    rewards, cumulative, anchor = [], 0., None
    series = []
    for i, row in enumerate(ref):
        _, r, term, trunc, info = env.step(0)
        rewards.append(r)
        cumulative += r
        if (abs(cumulative - float(row["total_" + arm])) > .0001 or
                (term or trunc) != (i == len(ref)-1) or bool(info.get("stalled")) != bool(int(row["no_progress_cut"]))):
            raise ValueError(f"Lệch lượt {episode}, {arm}, bước {i+1}")
        if anchor is None and info["x_pos"] >= 2700:
            anchor = i
        series.append([info["x_pos"], int(info["flag_get"]), round(cumulative, 2),
                       round(float(row["discounted_" + arm]), 2), *map(float, info["shaping"][:3])])
    segment = rewards[anchor:]
    discounted = sum(r * .99**t for t, r in enumerate(segment))
    if abs(discounted - float(ref[-1]["discounted_" + arm])) > .0001:
        raise ValueError("Sai tổng chiết khấu")
    progress, flag, penalty, withheld = info["episode_shaping"]
    env.close()
    return dict(episode=episode, arm=arm, last=len(ref), anchor=anchor+1, base=sum(float(r["base"]) for r in ref),
                progress=progress, flag=flag, penalty=penalty, withheld=withheld,
                total=cumulative, segment=sum(segment), discounted=discounted), series


def main():
    rows, data = [], {}
    for arm in "ABC":
        data[arm] = []
        for episode in (2, 21):
            row, series = verify(episode, arm)
            rows.append(row)
            data[arm].append(series)
    write_csv(ROOT / "decomposition.csv", rows)
    template = Path(__file__).with_name("ppo_demo.html").read_text()
    (ROOT / "demo.html").write_text(template.replace("__DATA__", json.dumps(data, separators=(",", ":"))))


if __name__ == "__main__":
    main()
