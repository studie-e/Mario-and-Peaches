"""Kiểm tra chỉ đọc bộ thí nghiệm đã khóa. --replay chấm lại khi đủ 17 model."""
import argparse
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from scripts.ppo_suite import ROOT, SOURCE, SOURCE_HASH, FINAL, EVAL_SEEDS, digest, jobs, read_csv, validate_train


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_eval(data, name, seed):
    expected = np.random.default_rng(seed).integers(0, 31, 20).tolist()
    require(data["noop_steps"] == expected and data["seed"] == seed, "Sai NOOP hoặc seed")
    require(data["episodes"] == len(data["x_pos"]) == len(data["steps"]) == 20, "Sai số lượt")
    require(data["level"] == name[:3] and data["global_step"] == FINAL, "Sai màn hoặc bước")
    require(data["checkpoint"] == f"../{name}/checkpoints/step_{FINAL:09d}.pt", "Sai checkpoint")
    require(all(type(v) is int and 0 < v <= 3000 for v in data["steps"]), "Sai độ dài")
    require(isclose(data["mean_x_pos"], np.mean(data["x_pos"])), "Sai x trung bình")
    wins = 20 * data["flag_rate"]
    require(0 <= wins <= 20 and isclose(wins, round(wins), abs_tol=1e-8), "Sai số cờ")
    require(data["threshold"] == .8 and data["solved"] == (wins >= 16), "Sai ngưỡng")
    return round(wins)


def check_logs(run, cfg):
    validate_train(run, cfg)
    progress = read_csv(run / "progress.csv")
    expected = list(range(4096, FINAL + 1, 4096))
    for table in (progress, read_csv(run / "reward_stats.csv")):
        require([int(r["global_step"]) for r in table] == expected, "Thiếu hoặc lặp rollout")
        require(all(isfinite(float(v)) for row in table for v in row.values()), "NaN/Inf trong log")
    counts = np.zeros(16, dtype=int)
    lengths = np.zeros(16, dtype=int)
    episodes = read_csv(run / "episodes.csv")
    for row in episodes:
        i = int(row["env_id"])
        require(0 <= i < 16 and int(row["seed"]) == cfg.seed and row["level"] == cfg.level
                and int(row["start_step"]) == 0, "Sai phiên hoặc môi trường")
        counts[i] += 1
        lengths[i] += int(row["length"])
        require(int(row["episode"]) == counts[i] and int(row["global_step"]) == 16 * lengths[i],
                f"Sai thứ tự tại {row['global_step']}")
        raw = sum(float(row[k]) for k in ["base_return", "progress_bonus", "flag_bonus", "stall_penalty"])
        require(isclose(raw, float(row["raw_return"]), abs_tol=1e-5), "Sai tổng thưởng")
        require(bool(int(row["flag_get"])) == (row["reason"] == "flag"), "Sai kết thúc có cờ")
        if cfg.level == "4-2":
            require(0 <= int(row["warp_steps"]) <= int(row["length"]), "Sai số bước warp")
            require(float(row["flag_bonus"]) == 10 * int(row["flag_get"]), "Sai thưởng cờ")
            if row["reason"] == "no_progress":
                require(row["truncated"] == "1" and row["terminated"] == "0", "Sai cắt kẹt")
    require(all(lengths <= FINAL // 16), "Vượt bước train")
    if cfg.level == "4-2":
        warp = read_csv(run / "warp_steps.csv")
        require([int(r["global_step"]) for r in warp] == expected, "Sai rollout warp")
        unfinished = sum(int(r["warp_steps"]) for r in warp) - sum(int(r["warp_steps"]) for r in episodes)
        require(0 <= unfinished <= FINAL - sum(lengths), "Sai phần warp ở lượt chưa xong")
    return episodes


def check_checkpoints(run, cfg, torch, published=False):
    for step in ((FINAL,) if published else (503808, FINAL)):
        path = run / "checkpoints" / f"step_{step:09d}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        require(ck["global_step"] == step and ck["config"] == OmegaConf.to_container(cfg, resolve=True),
                f"Sai metadata {path}")
        require(ck["model"] and all(torch.isfinite(t).all() for t in ck["model"].values()),
                f"Sai tensor {path}")
    require(digest(path) == json.loads((run / "trained.json").read_text())["sha256"], "Sai hash model cuối")
    return path


def recheck(ck, data, count):
    from mario_ppo.evaluate import evaluate_checkpoint
    again = evaluate_checkpoint(ck, level=data["level"], episodes=count, seed=data["seed"])
    for key in ("noop_steps", "steps", "x_pos"):
        require(again[key] == data[key][:count], f"{ck} lệch {key}")
    if count == data["episodes"]:
        require(again["flag_rate"] == data["flag_rate"], f"{ck} lệch flag_rate")
    print(f"Khớp {count} lượt seed {data['seed']} của {ck.parent.parent.name}", flush=True)


def check_summary(run, episodes, wins):
    level42 = run.name.startswith("4-2")
    table = read_csv(run.parent / ("summary-42.csv" if level42 else "summary-gamma.csv"))
    matches = [r for r in table if r["run"] == run.name]
    require(len(matches) == 1, "Thiếu hoặc trùng dòng tổng hợp")
    row = matches[0]
    require(int(row["wins"]) == sum(wins) and int(row["eval_n"]) == 60 and
            isclose(float(row["flag_rate"]), sum(wins)/60), "Tỷ lệ cờ lệch JSON")
    for s, w in zip(EVAL_SEEDS, wins):
        require(int(row[f"wins_{s}"]) == w, f"Sai số cờ seed {s}")
    if level42:
        hits = sum(int(r["warp_steps"]) > 0 for r in episodes)
        warp = sum(int(r["warp_steps"]) for r in read_csv(run / "warp_steps.csv"))
        require(isclose(float(row["warp_episode_rate"]), hits/len(episodes)) and
                isclose(float(row["warp_step_rate"]), warp/FINAL), "Sai tỷ trọng warp")
    else:
        rates = [float(r["flag_rate"]) for r in read_csv(run / "progress.csv")]
        require(isclose(float(row["auc"]), sum(rates)/245), "Sai AUC")
        first = next((str(4096*i) for i, rate in enumerate(rates, 1) if rate >= .8), "")
        require(row["first_80"] == first, "Sai mốc đầu đạt 0,8")


def published_hash_matches(path, expected):
    # Git có thể đổi CRLF/LF của mã và YAML. Tệp nhị phân phải khớp từng byte.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return True
    if path.suffix not in {".py", ".yaml"}:
        return False
    lf = data.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(v).hexdigest() == expected for v in (lf, lf.replace(b"\n", b"\r\n")))


def audit(root, replay, published=False):
    plan = json.loads((root / "protocol.json").read_text())
    configs = dict(jobs())
    require(plan["jobs"] == list(configs) and len(configs) == 17, "Sai ma trận")
    require(plan["eval_seeds"] == list(EVAL_SEEDS) and plan["episodes"] == 20, "Sai giao thức chấm")
    require(digest(SOURCE) == plan["source_sha256"] == SOURCE_HASH, "Sai nguồn chuyển giao")
    for path, sha in plan["sha256"].items():
        if published:
            if path == "start.pt":
                continue  # Tệp tạm chỉ có trên máy train. Đã kiểm hash SOURCE ở trên.
            file = Path(path[7:]) if path.startswith("frozen/") else root / path
            require(published_hash_matches(file, sha), f"Hash thay đổi {file}")
        else:
            require(digest(root / path) == sha, f"Hash thay đổi {path}")
    if not published:
        require(digest(Path("mario_ppo/evaluate.py")) == plan["sha256"]["frozen/mario_ppo/evaluate.py"],
                "Bộ chấm hiện tại khác bản khóa")
    else:
        print("Bản công bố chỉ kiểm checkpoint cuối, mã trong repo và nguồn 1-4, bỏ qua start.pt.")
    for name, cfg in configs.items():
        require(cfg == OmegaConf.load(root / "configs" / f"{name}.yaml"), f"Sai cấu hình {name}")
    print("Khớp hash, giao thức và 17 cấu hình", flush=True)
    done = published or json.loads((root / "status.json").read_text())["stage"] == "complete"
    validated = 0
    for name, cfg in configs.items():
        run = root / name
        if not (run / "trained.json").exists():
            continue
        import torch
        torch.set_num_threads(1)
        print("Kiểm tra", name, flush=True)
        ck = check_checkpoints(run, cfg, torch, published)
        episodes = check_logs(run, cfg)
        values = {}
        for seed in EVAL_SEEDS:
            path = run / f"eval-{seed}.json"
            if path.exists():
                data = json.loads(path.read_text())
                values[seed] = check_eval(data, name, seed)
                if done and replay and seed == 2026:
                    recheck(ck, data, 20 if name in ("4-2-A-s11", "1-1-g90-n90-s11") else 1)
        if len(values) == 3:
            if done:
                check_summary(run, episodes, list(values.values()))
            validated += 1
    print(f"{validated}/17 model có đủ ba JSON hợp lệ")
    if not done:
        return 2
    require(validated == 17, "Báo hoàn thành nhưng thiếu dữ liệu")
    for file, n in {"paired.csv": 6, "gamma-pairs.csv": 8, "actions-all.csv": 54,
                    "summary-42.csv": 9, "summary-gamma.csv": 8}.items():
        require(len(read_csv(root / file)) == n, f"Sai số dòng {file}")
    print("Đã kiểm phần tự động. Đọc REVIEW.md trước khi chốt điểm.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--published", action="store_true", help="Kiểm bản Git chỉ có checkpoint cuối")
    args = parser.parse_args()
    raise SystemExit(audit(args.root, args.replay, args.published))
