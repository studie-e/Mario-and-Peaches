"""Ép bảy hành động tại một trạng thái rồi để mạng tự chơi tiếp. Chỉ chạy trên Linux/WSL.

    python -m scripts.ppo_validation.seven_action_branches chi21                 # lượt 21 của Chi, bước 242
    python -m scripts.ppo_validation.seven_action_branches chi21 --morning       # chỉ năm seed 4101-4105
    python -m scripts.ppo_validation.seven_action_branches validation            # 12 lượt, 5 seed gốc rồi 5 seed bổ sung
    python -m scripts.ppo_validation.seven_action_branches train --part 1/3      # 20 trong 60 lượt train
    python -m scripts.ppo_validation.seven_action_branches test --part 1/2       # 14 trong 28 lượt test, log không in số cờ

Lượt, mốc x và seed của ba tập cuối đọc từ bảng 100 lượt của nhóm (xem train_test_sampling.py).

Mỗi tiến trình phát lại tiền tố đúng một lần rồi `fork` cho từng nhánh. Tiến trình con nhận bản sao
nguyên vẹn của giả lập, wrapper và bộ đệm bốn ảnh. Kết quả ghi theo từng bộ đủ bảy hành động, chạy lại
lệnh cũ sẽ bỏ qua bộ đã có.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model
from scripts.ppo_validation.experiment_protocol import CHECKPOINTS, PROTOCOL, ROOT, digest, load
from scripts.ppo_validation.train_test_sampling import episodes, load_supplement

STATE_FIELDS = ["state_id", "checkpoint", "episode", "prefix_seed", "noops", "step", "obs_hash", "split",
                *[f"p{i}" for i in range(7)], "entropy", "critic", "proposed", "x", "y", "target_x", "status",
                "control_flag", "control_steps", "control_x", "control_reason"]
BRANCH_FIELDS = ["state_id", "continuation_seed", "action", "flag", "end_x", "steps_left_used", "prefix_steps",
                 "elapsed_s", "stop_reason", "valid", "obs_hash"]


def stop_reason(term, trunc, info, steps, limit):
    if info.get("flag_get", False):
        return "flag"
    if term:
        return "time_up" if int(info.get("time", 1)) <= 0 else "death"
    if trunc:
        return "truncated"
    return "step_limit" if steps >= limit else "running"


def play_on(model, env, obs, first_action, step, limit):
    """Thực thi `first_action` ở quyết định thứ `step` (đếm từ 1), sau đó mạng tự chọn."""
    action = first_action
    while True:
        obs, _, term, trunc, info = env.step(int(action))
        if term or trunc or step >= limit:
            return dict(flag=int(bool(info.get("flag_get", False))), end_x=int(info["x_pos"]), end_step=step,
                        stop_reason=stop_reason(term, trunc, info, step, limit))
        action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
        step += 1


def in_child(function):
    """Chạy `function` trong bản sao fork và nhận kết quả JSON. Con chết giữa chừng trả None."""
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        code = 1
        try:
            with os.fdopen(write, "w") as stream:
                stream.write(json.dumps(function()))
            code = 0
        finally:
            os._exit(code)
    os.close(write)
    with os.fdopen(read) as stream:
        text = stream.read()
    _, status = os.waitpid(pid, 0)
    return json.loads(text) if status == 0 and text else None


def observe(model, encoder, obs):
    """Xác suất, entropy, critic của chính mạng. Đặc trưng lấy từ bộ mã hóa chung để cùng nghĩa giữa các checkpoint."""
    batch = torch.as_tensor(np.asarray(obs)[None])
    with torch.no_grad():
        logits, value = model(batch)
        features = encoder(batch.float() / 255.0)
    p = torch.softmax(logits.double(), -1)[0].numpy()
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return p, entropy, float(value), features[0].numpy(), hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()


def play_prefix(model, env, spec, limit):
    """Chơi tới ngay trước quyết định cần can thiệp. Trả (obs, step, info), hoặc lý do không lấy được trạng thái."""
    obs, info = env.reset(seed=spec["env_seed"])
    for _ in range(spec["noops"]):
        obs, _, term, trunc, info = env.step(NOOP)
        if term or trunc:
            return "not_reached"
    if "rng_state" in spec:
        torch.set_rng_state(torch.from_numpy(spec["rng_state"]))
    else:
        torch.manual_seed(spec["prefix_seed"])
    step, passed_previous = 1, False
    while step < limit:
        x = int(info.get("x_pos", 0))
        if step == spec.get("step"):
            return obs, step, info
        if "target_x" in spec and x >= spec["target_x"]:
            # Vượt cả hai mốc trong cùng một bước thì mốc sau không phải trạng thái mới.
            return (obs, step, info) if passed_previous or "previous_x" not in spec else "same_step"
        passed_previous |= x >= spec.get("previous_x", float("inf"))
        action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
        obs, _, term, trunc, info = env.step(int(action))
        if term or trunc:
            return "not_reached"
        step += 1
    return "not_reached"


def run_job(job):
    spec, seeds, limit, want_control = job
    torch.set_num_threads(1)
    model, ck = load_model(CHECKPOINTS[spec["checkpoint"]])
    model.eval()
    encoder = load_model(PROTOCOL["search"]["source_checkpoint"])[0].eval().encoder
    env = make_env("4-2", **ck["config"]["env"], eval_mode=True)
    base = {k: spec.get(k, "") for k in ("state_id", "checkpoint", "episode", "prefix_seed", "noops", "split", "target_x")}
    try:
        reached = play_prefix(model, env, spec, limit)
        if isinstance(reached, str):
            return dict(base, status=reached), None, []
        obs, step, info = reached
        p, entropy, critic, features, obs_hash = observe(model, encoder, obs)
        # Luôn lấy mẫu tại bước can thiệp rồi mới ghi đè.
        proposed = int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0])
        state = dict(base, step=step, obs_hash=obs_hash, **{f"p{i}": repr(float(v)) for i, v in enumerate(p)},
                     entropy=entropy, critic=critic, proposed=proposed, x=int(info["x_pos"]), y=int(info["y_pos"]),
                     status="ok")
        if want_control:
            end = in_child(lambda: play_on(model, env, obs, proposed, step, limit))
            if end:
                state.update(control_flag=end["flag"], control_steps=end["end_step"], control_x=end["end_x"],
                             control_reason=end["stop_reason"])
        rows = []
        for seed in seeds:
            for action in range(7):
                def branch(seed=seed, action=action):
                    torch.manual_seed(seed)
                    return play_on(model, env, obs, action, step, limit)
                started = time.perf_counter()
                end = in_child(branch)
                row = dict(state_id=spec["state_id"], continuation_seed=seed, action=action, prefix_steps=step - 1,
                           elapsed_s=round(time.perf_counter() - started, 2), obs_hash=obs_hash)
                if end is None:
                    row.update(flag="", end_x="", steps_left_used="", stop_reason="interrupted", valid=0)
                else:
                    row.update(flag=end["flag"], end_x=end["end_x"], steps_left_used=end["end_step"] - step + 1,
                               stop_reason=end["stop_reason"], valid=1)
                rows.append(row)
        return state, features, rows
    finally:
        env.close()


def chi21_spec(plan):
    from scripts.replay_4_2 import episode_states
    case = plan["chi21"]
    ref = json.loads(Path(case["reference"]).read_text())
    i = case["episode"] - 1
    if ref["noop_steps"][i] != case["noops"]:
        raise ValueError("NOOP khác JSON gốc")
    short = dict(ref, steps=ref["steps"][:i + 1])
    return dict(state_id=case["state_id"], checkpoint=case["checkpoint"], episode=case["episode"],
                prefix_seed=ref["seed"], env_seed=ref["seed"] + i, noops=case["noops"], step=case["step"],
                rng_state=episode_states(short)[i], split="illustration")


def sampled_specs(rows, split):
    for row in rows:
        name, seed = row["checkpoint"], row["prefix_seed"]
        noops = int(np.random.default_rng(seed).integers(0, 31))
        for k, mark in enumerate(row["marks"], 1):
            spec = dict(state_id=f"{name}-{seed}-{k}", checkpoint=name, episode=f"{name}-{seed}", prefix_seed=seed,
                        env_seed=seed, noops=noops, target_x=mark, split=split)
            yield dict(spec, previous_x=row["marks"][k - 2]) if k > 1 else spec


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows, append=False):
    new = not (append and path.exists())
    with path.open("a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def collect(specs, seeds, out, limit, workers, blind=False):
    out.mkdir(parents=True, exist_ok=True)
    states = {r["state_id"]: r for r in read_rows(out / "states.csv")}
    for spec in specs:
        old = states.get(spec["state_id"])
        if old and "target_x" in spec and float(old["target_x"]) != spec["target_x"]:
            raise ValueError(f"{out} chứa {spec['state_id']} lấy ở mốc x khác bảng của nhóm, là output của notebook cũ. "
                             "Bỏ input đó rồi chạy lại.")
    done = {(r["state_id"], int(r["continuation_seed"])) for r in read_rows(out / "branches.csv")}
    feature_path = out / "features.npz"
    features = {}
    if feature_path.exists():
        with np.load(feature_path) as data:
            features = dict(zip(data["state_id"].tolist(), data["features"]))
    jobs = []
    for spec in specs:
        if states.get(spec["state_id"], {}).get("status") in ("not_reached", "same_step"):
            continue
        todo = [s for s in seeds if (spec["state_id"], s) not in done]
        # Lượt đối chứng đi riêng. Mỗi job phát lại tiền tố độc lập nên obs_hash phải trùng nhau.
        if not states.get(spec["state_id"], {}).get("control_reason"):
            jobs.append((spec, [], limit, True))
        jobs += [(spec, [s], limit, False) for s in todo]
    print(f"{len(jobs)} job, {workers} tiến trình", flush=True)
    started = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for n, (state, vector, rows) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            key = state["state_id"]
            if state["status"] == "ok":
                known = states.get(key)
                if known and known["status"] == "ok" and known["obs_hash"] != state["obs_hash"]:
                    raise ValueError(f"{key}: hai lần phát lại cho hai ảnh khác nhau")
                if known is None or state.get("control_reason"):
                    states[key] = state
                features[key] = vector
            else:
                states[key] = state
            write_rows(out / "states.csv", STATE_FIELDS, [states[k] for k in sorted(states)])
            if rows:
                write_rows(out / "branches.csv", BRANCH_FIELDS, rows, append=True)
            if features:
                names = sorted(features)
                np.savez_compressed(feature_path, state_id=np.array(names), features=np.stack([features[k] for k in names]))
            print(f"{n}/{len(jobs)} {key} {'đã ghi' if blind else [r['flag'] for r in rows]} {time.time() - started:.0f}s", flush=True)
    return states


def keep_original(out, seeds):
    """Chép riêng các nhánh thuộc bộ seed gốc của validation trước khi chạy seed bổ sung."""
    rows = [r for r in read_rows(out / "branches.csv") if int(r["continuation_seed"]) in set(seeds)]
    write_rows(out / "branches_original.csv", BRANCH_FIELDS, rows)


def check_control(state, expected):
    got = dict(flag=int(state["control_flag"]), steps=int(state["control_steps"]), end_x=int(state["control_x"]),
               proposed=int(state["proposed"]))
    if got != expected:
        raise ValueError(f"Lượt đối chứng {got} khác bản ghi {expected}. Dừng ca này, không đổi seed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=["chi21", "validation", "train", "test"])
    parser.add_argument("--part", default="1/1", help="phần k/n của tập, để chia nhiều máy")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--morning", action="store_true")
    args = parser.parse_args()
    plan = load(args.root)
    if digest(plan["search"]["source_checkpoint"]) != plan["source_sha256"]:
        raise ValueError("Sai SHA-256 bộ mã hóa chung")
    rows = []
    if args.group != "chi21":
        load_supplement(args.root)
        part = tuple(map(int, args.part.split("/")))
        rows = episodes(args.group, part)
    for name in {r["checkpoint"] for r in rows} or {"Chi"}:
        if digest(CHECKPOINTS[name]) != plan["checkpoint_sha256"][name]:
            raise ValueError(f"Sai SHA-256 {name}")
    limit = plan["max_agent_steps"]
    if args.group == "chi21":
        case = plan["chi21"]
        spec = chi21_spec(plan)
        # Đối chứng phải khớp trước khi mở bất kỳ nhánh nào.
        states = collect([spec], [], args.root / "chi21", limit, 1)
        check_control(states["Chi-21"], case["expected_control"])
        print("Đối chứng khớp bản ghi gốc", flush=True)
        seeds = case["morning_seeds"] if args.morning else case["seeds_select"] + case["seeds_estimate"]
        collect([spec], seeds, args.root / "chi21", limit, args.workers)
    else:
        out = args.root / (args.group if part[1] == 1 else f"{args.group}_part{part[0]}")
        specs, seeds, extra = list(sampled_specs(rows, args.group)), rows[0]["seeds"], rows[0]["extra_seeds"]
        collect(specs, seeds, out, limit, args.workers, blind=args.group == "test")
        if extra:
            keep_original(out, seeds)
            collect(specs, extra, out, limit, args.workers, blind=args.group == "test")


if __name__ == "__main__":
    main()
