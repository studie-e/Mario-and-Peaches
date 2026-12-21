"""Matched one-decision rollouts on 4-2. Run as python -m scripts.branch_42."""
import argparse
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from mario_ppo.evaluate import load_model
from mario_ppo.env import make_env
from scripts.ppo_suite import SOURCE, SOURCE_HASH, ROOT, digest, read_csv, save

BASE = Path("results/ppo-adaptive/hien")
TRACE = Path("results/hien-4-2-replay-20261220")
CHI = Path("runs/4-2/chi/checkpoint_1m.pt")
CASES = {"B11-01": ("B11", 1, 189), "Chi-02": ("Chi", 2, 248), "Chi-21": ("Chi", 21, 242)}
SEEDS = list(range(4101, 4106))


def write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def checkpoint(name):
    if name == "Chi":
        return CHI, "3334aaa72a02b73a6fc025c45ca473056efbc73a95ec5ebab4a3cdb12213a977"
    run = ROOT / f"4-2-{name[0]}-s{name[1:]}"
    return run / "checkpoints/step_001003520.pt", json.loads((run/"trained.json").read_text())["sha256"]


@lru_cache(None)
def policy(name):
    path, sha = checkpoint(name) if name != "encoder" else (SOURCE, SOURCE_HASH)
    if digest(path) != sha:
        raise ValueError(f"Checkpoint changed: {path}")
    model, ck = load_model(path)
    return model.eval(), ck["config"]["env"]


def reset(env, start, n):
    obs, info = env.reset(seed=start)
    for _ in range(n):
        obs, _, term, trunc, info = env.step(0)
        if term or trunc:
            raise ValueError("Episode ended during NOOP")
    return obs, info


def sha_obs(obs):
    return hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()


@torch.inference_mode()
def reference(key):
    tic = time.monotonic()
    case = key in CASES
    old = []
    if case:
        name, ep, t = CASES[key]
        seed = 2026
        n = int(np.random.default_rng(seed).integers(0, 31, ep)[-1])
        if name == "Chi":
            old = read_csv(TRACE/f"trace-{ep}.csv")
    else:
        name, seed = key.split("-")
        ep, seed = 1, int(seed)
        n = int(np.random.default_rng(seed).integers(0, 31))
    model, cfg = policy(name)
    encoder = policy("encoder")[0].encoder
    env = make_env("4-2", **dict(cfg, eval_mode=True))
    states, prefix = [], []
    try:
        obs, info = reset(env, seed+ep-1, n)
        torch.manual_seed(seed)
        if ep > 1:
            prior = sum(int(v["steps"]) for v in read_csv(TRACE/"replay.csv")[:ep-1])
            weights = torch.ones(1, 7)
            for _ in range(prior):
                torch.multinomial(weights, 1)
        for step in range(1, 3001):
            img = torch.as_tensor(np.asarray(obs)[None])
            if case:
                capture = step == t
            else:
                capture = len(states) < 2 and info.get("x_pos", 0) >= (1900, 2400)[len(states)]
            if capture:
                rng = torch.get_rng_state().tolist()
            action = int(model.act(img)[0])
            if capture:
                logits, val = model(img)
                dist = torch.distributions.Categorical(logits=logits)
                sid = key if case else f"{key}-{len(states)+1}"
                row = dict(state_id=sid, checkpoint=name, episode=ep, prefix_seed=seed,
                           noops=n, step=step, obs_hash=sha_obs(obs),
                           split="demo" if case else ("holdout" if name == "B22" else "pilot"),
                           proposed=action, x=int(info["x_pos"]), y=int(info["y_pos"]),
                           entropy=float(dist.entropy()), critic=float(val),
                           **{f"p{i}": v for i, v in enumerate(dist.probs[0].tolist())})
                states.append(dict(row=row, features=encoder(img.float()/255)[0].tolist(),
                                   prefix=prefix.copy(), rng=rng))
            prefix.append(action)
            obs, _, term, trunc, info = env.step(action)
            if old and (int(old[step-1]["action"]) != action or int(old[step-1]["x"]) != info["x_pos"]):
                raise ValueError(f"Replay mismatch {key} at {step}")
            if term or trunc or (not case and len(states) == 2):
                break
        if case:
            expected = {"B11-01": (1979, 3538, 0, 4), "Chi-02": (2000, 3567, 0, 5),
                        "Chi-21": (422, 3161, 1, 4)}[key]
            if (step, info["x_pos"], int(info["flag_get"]), states[0]["row"]["proposed"]) != expected:
                raise ValueError(f"Control failed {key}")
        return dict(key=key, states=states, steps=step, end_x=int(info["x_pos"]),
                    flag=int(info["flag_get"]), noops=n, seconds=time.monotonic()-tic)
    finally:
        env.close()


@torch.inference_mode()
def branch(task):
    state, seed, action = task
    r = state["row"]
    tic = time.monotonic()
    model, cfg = policy(r["checkpoint"])
    env = make_env("4-2", **dict(cfg, eval_mode=True))
    try:
        obs, info = reset(env, r["prefix_seed"]+r["episode"]-1, r["noops"])
        for a in state["prefix"]:
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                raise ValueError("Early termination during replay")
        if sha_obs(obs) != r["obs_hash"] or (info["x_pos"], info["y_pos"]) != (r["x"], r["y"]):
            raise ValueError("State mismatch "+r["state_id"])
        torch.set_rng_state(torch.tensor(state["rng"], dtype=torch.uint8))
        for step in range(r["step"], 3001):
            a = int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0])
            if step == r["step"]:
                if a != r["proposed"]:
                    raise ValueError("Different original action")
                a = action
                torch.manual_seed(seed)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        reason = ("flag" if info["flag_get"] else "timeout" if info.get("time") == 0 else
                  "terminal" if term else "truncated" if trunc else "limit")
        return dict(state_id=r["state_id"], continuation_seed=seed, action=action,
                    flag=int(info["flag_get"]), end_x=int(info["x_pos"]), steps_left_used=step-r["step"]+1,
                    prefix_steps=r["step"]-1, noops=r["noops"], elapsed_s=round(time.monotonic()-tic, 4),
                    stop_reason=reason, valid=1, obs_hash=r["obs_hash"])
    finally:
        env.close()


def metrics(row, rows):
    groups = {}
    for rec in rows:
        if rec["obs_hash"] != row["obs_hash"] or rec["valid"] != 1:
            raise ValueError("Invalid branch")
        g = groups.setdefault(rec["continuation_seed"], {})
        if rec["action"] in g:
            raise ValueError("Duplicate action")
        g[rec["action"]] = rec["flag"]
    valid = [g for g in groups.values() if set(g) == set(range(7))]
    if not valid:
        return None
    q = np.mean([[g[i] for i in range(7)] for g in valid], axis=0)
    p = [row[f"p{i}"] for i in range(7)]
    return dict(state_id=row["state_id"], sets=len(valid), entropy=row["entropy"],
                D=float(np.ptp(q)), R=float(q.max()-q@p), **{f"q{i}": q[i] for i in range(7)})


def run(folder, mode, workers):
    start = time.monotonic()
    parts = folder/"parts"
    parts.mkdir(exist_ok=True)
    keys = list(CASES) if mode == "demo" else [f"{m}-{s}" for s in range(6201, 6204)
                                                 for m in ("B11", "C11", "C33", "B22")]
    names = ["B11","Chi"] if mode == "demo" else ["B11","C11","C33","B22"]
    meta = dict(keys=keys, seeds=SEEDS, encoder=SOURCE_HASH, mode=mode, torch=str(torch.__version__),
                checkpoints={m: checkpoint(m)[1] for m in names}, script=digest(Path(__file__)),
                selection="fixed examples" if mode=="demo" else "first x >= 1900 and 2400; retain incomplete episodes")
    manifest = folder/"protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["protocol"] != meta:
            raise ValueError("Run changed. Use a new directory.")
    else:
        save(manifest, dict(protocol=meta, command=sys.argv, workers=workers,
                            commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()))
    with mp.get_context("fork").Pool(workers) as pool:
        refs = {}
        for key in keys:
            path = parts/f"ref-{key}.json"
            if path.exists():
                refs[key] = json.loads(path.read_text())
        for item in pool.imap_unordered(reference, [k for k in keys if k not in refs]):
            refs[item["key"]] = item
            save(parts/f"ref-{item['key']}.json", item)
            print(mode, "reference", item["key"], item["steps"], len(item["states"]), flush=True)
        write(folder/"controls.csv", [{k:v for k,v in refs[key].items() if k!="states"} for key in keys])
        states = {s["row"]["state_id"]:s for key in keys for s in refs[key]["states"]}
        if not states:
            raise ValueError("No sampled state")
        write(folder/"states.csv", [s["row"] for s in states.values()])
        np.savez_compressed(folder/"features.npz",state_id=list(states),
                            features=np.array([s["features"] for s in states.values()],dtype=np.float32))
        results, tasks = {}, []
        for seed in SEEDS:
            for sid,s in states.items():
                for act in range(7):
                    key = f"{sid}-{seed}-{act}"
                    path = parts/f"{key}.json"
                    if path.exists():
                        results[key] = json.loads(path.read_text())
                    else:
                        tasks.append((s,seed,act))

        def report():
            rows = [results[k] for k in sorted(results)]
            write(folder/"branches.csv", rows)
            summary = [metrics(s["row"], [r for r in rows if r["state_id"] == sid]) for sid,s in states.items()]
            complete = [r for r in summary if r is not None]
            write(folder/"metrics.csv",complete)
            status = dict(mode=mode, states=len(states), branches=len(rows), target=len(states)*35,
                          complete_sets=sum(r["sets"] for r in complete), wall_this_run=round(time.monotonic()-start,2),
                          env_steps=sum(r["steps_left_used"]+r["prefix_steps"]+r["noops"] for r in rows)
                          + sum(r["steps"]+r["noops"] for r in refs.values()))
            save(folder/"status.json",status)
            print(status,flush=True)
        report()
        for r in pool.imap_unordered(branch, tasks):
            key = f"{r['state_id']}-{r['continuation_seed']}-{r['action']}"
            save(parts/f"{key}.json",r)
            results[key] = r
            if len(results)%7 == 0:
                report()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--mode",choices=["demo","pilot","both"],default="both")
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for mode in (["demo","pilot"] if args.mode=="both" else [args.mode]):
        folder=args.root/mode
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/"queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(folder,mode,args.workers)
