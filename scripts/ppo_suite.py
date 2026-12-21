"""Chạy tuần tự kế hoạch nhóm 10 trên Ubuntu. Từ gốc repo: python -m scripts.ppo_suite."""
import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from omegaconf import OmegaConf

ROOT = Path("results/ppo-team-20261220")
SOURCE = Path("best_models/1-4/selected-20261204/checkpoint.pt")
SOURCE_HASH = "8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191"
EVAL_SEEDS = (2026, 123, 731)
FINAL = 1_003_520


def jobs():
    defaults = OmegaConf.load("configs/default.yaml")
    defaults.device = "cpu"
    defaults.video = False
    defaults.env.seeded_noops = True
    defaults.algo.total_steps = 1_000_000
    for seed, order in [(11, "ABC"), (22, "BCA"), (33, "CAB")]:
        for arm in order:
            name = f"4-2-{arm}-s{seed}"
            yield name, OmegaConf.merge(defaults, dict(
                seed=seed, level="4-2", run_dir=f"../{name}", resume="../start.pt",
                algo=dict(gamma=.99),
                env=dict(gamma=.99, shaping_flag_bonus=10, shaping_progress_bonus=0 if arm == "A" else .01,
                         shaping_progress_cap=3161 if arm == "C" else None,
                         shaping_stall_grace_steps=30, shaping_stall_penalty=.05, max_no_progress_steps=150)))
    for seed in (11, 22):
        for gae in (90, 99):
            for norm in (90, 99):
                name = f"1-1-g{gae}-n{norm}-s{seed}"
                yield name, OmegaConf.merge(defaults, dict(
                    seed=seed, level="1-1", run_dir=f"../{name}", resume=None,
                    algo=dict(gamma=gae / 100), env=dict(gamma=norm / 100)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def status(root, stage, **kwargs):
    data = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), stage=stage, **kwargs)
    save(root / "status.json", data)
    print(data, flush=True)


def prepare(root):
    import torch
    from scripts.chuyen_giao import main as transfer
    if digest(SOURCE) != SOURCE_HASH:
        raise ValueError("Sai SHA-256 nguồn 1-4")
    code = root / "frozen"
    code.mkdir()
    shutil.copytree("mario_ppo", code / "mario_ppo", ignore=shutil.ignore_patterns("__pycache__"))
    (code / "scripts").mkdir()
    for script in ("ppo_suite", "ppo_report", "ppo_probes", "replay_4_2"):
        shutil.copy2(Path(__file__).with_name(script + ".py"), code / "scripts")
    (root / "configs").mkdir()
    names = []
    for name, cfg in jobs():
        names.append(name)
        OmegaConf.save(cfg, root / "configs" / f"{name}.yaml")
    start = root / "start.pt"
    transfer([str(SOURCE), str(start)])
    ck = torch.load(start, weights_only=False, map_location="cpu")
    torch.testing.assert_close(ck["model"], torch.load(SOURCE, weights_only=False, map_location="cpu")["model"],
                               atol=0, rtol=0)
    if ck["global_step"] != 0 or ck["optimizer"]["state"]:
        raise ValueError("Nguồn chuyển giao chưa đặt lại")
    files = [start, *code.rglob("*.py"), *(root / "configs").glob("*.yaml")]
    if (root / "observations.npz").exists():
        files.append(root / "observations.npz")
    save(root / "protocol.json", dict(
        source=str(SOURCE), source_sha256=SOURCE_HASH, jobs=names, eval_seeds=EVAL_SEEDS, episodes=20,
        python=sys.version, packages={p: version(p) for p in ["torch", "gymnasium", "mo-gymnasium", "numpy"]},
        sha256={str(p.relative_to(root)): digest(p) for p in files}))


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate_train(run, cfg):
    import numpy as np
    if OmegaConf.load(run / "config.yaml") != cfg:
        raise ValueError(f"Sai cấu hình {run}")
    if [int(r["global_step"]) for r in read_csv(run / "evals.csv")] != [503808, FINAL]:
        raise ValueError(f"Thiếu mốc {run}")
    stats = read_csv(run / "reward_stats.csv")
    if len(stats) != 245 or int(stats[-1]["global_step"]) != FINAL:
        raise ValueError(f"Sai số rollout {run}")
    episodes = read_csv(run / "episodes.csv")
    streams = [np.random.default_rng(cfg.seed + i) for i in range(cfg.algo.num_envs)]
    for r in episodes:
        if int(r["noops"]) != streams[int(r["env_id"])].integers(0, cfg.env.noop_max + 1):
            raise ValueError(f"Lệch NOOP {run} tại {r['global_step']}")
    if cfg.level == "4-2":
        if any(r["reason"] == "no_progress" and int(r["length"]) < 150 for r in episodes):
            raise ValueError("Cắt trước ngưỡng 150")
        if sum(int(r["steps"]) for r in read_csv(run / "warp_steps.csv")) != FINAL:
            raise ValueError("Sai số bước")
        if cfg.env.shaping_progress_cap and any(float(r["progress_bonus"]) > 31.211 for r in episodes):
            raise ValueError("Vượt trần thưởng")
        if not cfg.env.shaping_progress_bonus and any(float(r["progress_bonus"]) for r in stats):
            raise ValueError("Nhánh A có bonus")


def execute(root, plan):
    code = root / "frozen"
    env = dict(os.environ, PYTHONPATH=str(code.resolve()), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for i, name in enumerate(plan["jobs"], 1):
        for file, expected in plan["sha256"].items():
            if digest(root / file) != expected:
                raise ValueError(f"Tệp đã thay đổi sau khi khóa: {file}")
        cfg = OmegaConf.load(root / "configs" / f"{name}.yaml")
        run = root / name
        ck = run / "checkpoints" / f"step_{FINAL:09d}.pt"
        if not (run / "trained.json").exists():
            # Không nối hai lịch giảm lr, không ghi đè lần chạy gián đoạn.
            if run.exists():
                run.rename(root / f"partial-{name}-{time.time_ns()}")
            run.mkdir()
            status(root, "train", index=i, job=name)
            with (run / "train.log").open("w") as log:
                subprocess.run([sys.executable, "-u", "-m", "mario_ppo.train", "--config",
                                f"../configs/{name}.yaml"], cwd=code, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            validate_train(run, cfg)
            save(run / "trained.json", dict(sha256=digest(ck)))
        if digest(ck) != json.loads((run / "trained.json").read_text())["sha256"]:
            raise ValueError(f"Sai hash {ck}")
        for seed in plan["eval_seeds"]:
            out = run / f"eval-{seed}.json"
            if not out.exists():
                status(root, "eval", index=i, job=name, seed=seed)
                with (run / "eval.log").open("a") as log:
                    subprocess.run([sys.executable, "-u", "-m", "mario_ppo.evaluate", "--ckpt",
                                    f"../{name}/checkpoints/{ck.name}", "--level", cfg.level,
                                    "--seed", str(seed), "--episodes", str(plan["episodes"]), "--out",
                                    f"../{name}/pending.json"], cwd=code, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                (run / "pending.json").replace(out)
            data = json.loads(out.read_text())
            if (data["seed"], data["episodes"], data["level"], data["global_step"]) != (
                    seed, plan["episodes"], cfg.level, FINAL):
                raise ValueError(f"Sai kết quả {out}")
        status(root, "report", index=i, job=name)
        subprocess.run([sys.executable, "-m", "scripts.ppo_report", "--root", ".."],
                       cwd=code, env=env, check=True)
    status(root, "complete", count=len(plan["jobs"]))


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--prepare-only", action="store_true")
    root_args = parser.parse_args()
    root = root_args.root
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not (root / "protocol.json").exists():
                prepare(root)
            if not root_args.prepare_only:
                execute(root, json.loads((root / "protocol.json").read_text()))
        except Exception as exc:
            status(root, "error", message=str(exc))
            raise


if __name__ == "__main__":
    main()
