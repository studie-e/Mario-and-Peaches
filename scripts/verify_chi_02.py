"""Kiểm độc lập nhánh Chi-02 trên checkpoint Chi 4-2 1M.

Tái lập đúng chuỗi RNG của lượt đánh giá thứ 2 (seed 2026): NOOP 5, phát lại tới
ngay trước bước 248, lấy mẫu hành động gốc rồi mới ghi đè. Chạy hai nhánh:
  - đối chứng: giữ hành động gốc (A) -> thua ở bước 2000, x = 3567;
  - can thiệp: thay bằng trái (action 6) -> thắng ở bước 401, x = 3161.

Script không sửa checkpoint, không dùng dữ liệu giả. Khi chạy trên máy có đủ
phụ thuộc môi trường (gymnasium, mo-gymnasium, nes-py), dùng:

    PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/verify_chi_02.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model
from scripts.replay_4_2 import episode_states

CHECKPOINT = Path("runs/4-2/chi/checkpoint_1m.pt")
REFERENCE = Path("runs/4-2/chi/evaluation_100.json")
TRACE = Path("results/hien-4-2-replay-20261220/trace-2.csv")
CHECKPOINT_SHA256 = "3334aaa72a02b73a6fc025c45ca473056efbc73a95ec5ebab4a3cdb12213a977"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_trace(path):
    if path is None or not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8") as stream:
        return {int(row["step"]): row for row in csv.DictReader(stream)}


def setup_episode(model, env_config, ref, states, episode):
    """Tạo môi trường và phát lại tiền tố tới ngay trước bước can thiệp."""
    index = episode - 1
    noop = int(ref["noop_steps"][index])
    env = make_env("4-2", **env_config, eval_mode=True)
    obs, info = env.reset(seed=int(ref["seed"]) + index)
    for _ in range(noop):
        obs, _, term, trunc, info = env.step(NOOP)
        if term or trunc:
            raise RuntimeError("Lượt kết thúc trong lúc chạy NOOP")
    torch.set_rng_state(torch.from_numpy(states[index]))
    return env, obs, info, noop


def replay_prefix(model, env, obs, info, trace, target_step, noop):
    """Phát lại các bước 1..target_step-1, đối chiếu trace nếu có."""
    for step in range(1, target_step):
        action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
        obs, reward, term, trunc, info = env.step(int(action))
        if term or trunc:
            raise RuntimeError(f"Lượt kết thúc ở bước tiền tố {step}")
        if step in trace:
            row = trace[step]
            if int(action) != int(row["action"]) or int(info["x_pos"]) != int(row["x"]):
                raise RuntimeError(
                    f"Lệch trace ở bước {step}: action {int(action)} vs {row['action']}, "
                    f"x {int(info['x_pos'])} vs {row['x']}"
                )
    return obs, info


def run_episode(model, env_config, ref, states, episode, target_step, forced_action=None,
                max_steps=3000, trace=None):
    """Chạy một lượt từ đầu; nếu forced_action khác None thì ghi đè ở target_step."""
    env, obs, info, noop = setup_episode(model, env_config, ref, states, episode)
    t0 = time.time()
    try:
        obs, info = replay_prefix(model, env, obs, info, trace, target_step, noop)
        pre_x = int(info["x_pos"])
        obs_hash = hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()
        action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
        original_action = int(action)
        decision_action = int(forced_action) if forced_action is not None else original_action
        with torch.no_grad():
            logits, values = model(torch.as_tensor(np.asarray(obs)[None]))
            probs = torch.softmax(logits, dim=-1)[0]
            entropy = torch.distributions.Categorical(logits=logits).entropy()[0]
        obs, reward, term, trunc, info = env.step(decision_action)
        steps = target_step
        while not (term or trunc) and steps < max_steps:
            action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
            obs, reward, term, trunc, info = env.step(int(action))
            steps += 1
        stop_reason = "flag" if info.get("flag_get") else ("terminated" if term else "truncated")
        return {
            "episode": episode,
            "noop": noop,
            "target_step": target_step,
            "original_action": original_action,
            "applied_action": decision_action,
            "forced_action": forced_action,
            "pre_x": pre_x,
            "obs_hash": obs_hash,
            "probs": [float(p) for p in probs],
            "entropy": float(entropy),
            "critic": float(values[0]),
            "flag": bool(info.get("flag_get", False)),
            "end_x": int(info.get("x_pos", 0)),
            "steps": steps,
            "steps_left_used": steps - target_step,
            "stop_reason": stop_reason,
            "elapsed_s": round(time.time() - t0, 2),
        }
    finally:
        env.close()


def verify(checkpoint=CHECKPOINT, reference=REFERENCE, trace=TRACE, episode=2,
           target_step=248, forced_action=6, run_control=True, out=None):
    torch.set_num_threads(1)
    checkpoint, reference = Path(checkpoint), Path(reference)
    ckpt_hash = sha256_file(checkpoint)
    if checkpoint == CHECKPOINT and ckpt_hash != CHECKPOINT_SHA256:
        raise RuntimeError(f"Sai SHA-256 checkpoint: {ckpt_hash}")
    model, ck = load_model(checkpoint)
    model.eval()
    ref = json.loads(reference.read_text())
    states = episode_states(ref)
    trace_rows = read_trace(trace)
    env_config = ck["config"]["env"]

    result = {
        "checkpoint": checkpoint.as_posix(),
        "checkpoint_sha256": ckpt_hash,
        "seed": int(ref["seed"]),
        "episode": episode,
        "target_step": target_step,
        "forced_action": forced_action,
        "continuation": "original_rng_after_sampling",
    }
    if run_control:
        control = run_episode(model, env_config, ref, states, episode, target_step,
                              forced_action=None, trace=trace_rows)
        index = episode - 1
        if (control["steps"], control["end_x"]) != (
                int(ref["steps"][index]), int(ref["x_pos"][index])):
            raise RuntimeError(f"Đối chứng không khớp JSON gốc: {control}")
        if (episode, target_step) == (2, 248) and (
                control["flag"] or control["original_action"] != 5 or control["pre_x"] != 2472):
            raise RuntimeError(f"Đối chứng bước 248 không khớp mốc Chi-02: {control}")
        result["control"] = control
    branch = run_episode(model, env_config, ref, states, episode, target_step,
                         forced_action=forced_action, trace=trace_rows)
    if (episode, target_step) == (2, 248) and (
            branch["original_action"] != 5 or branch["pre_x"] != 2472):
        raise RuntimeError(f"Trạng thái bước 248 không khớp mốc Chi-02: {branch}")
    if (episode, target_step, forced_action) == (2, 248, 6) and (
            branch["flag"], branch["steps"], branch["end_x"]) != (True, 401, 3161):
        raise RuntimeError(f"Nhánh trái không khớp mốc Chi-02: {branch}")
    result["branch"] = branch

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--episode", type=int, default=2)
    parser.add_argument("--step", type=int, default=248)
    parser.add_argument("--forced-action", type=int, default=6)
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = verify(args.checkpoint, args.reference, args.trace, args.episode,
                    args.step, args.forced_action, not args.skip_control, args.out)
    if "control" in result:
        c = result["control"]
        print(f"control: steps={c['steps']}, x={c['end_x']}, flag={c['flag']}, "
              f"original_action={c['original_action']}, obs_hash={c['obs_hash'][:16]}")
    b = result["branch"]
    print(f"branch: steps={b['steps']}, x={b['end_x']}, flag={b['flag']}, "
          f"original_action={b['original_action']}, obs_hash={b['obs_hash'][:16]}")


if __name__ == "__main__":
    main()
