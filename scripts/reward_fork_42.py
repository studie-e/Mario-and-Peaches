"""Replay seed 11 from step zero. Change only rollout 39, then restore B.
Runs in its own WSL process. Does not patch source files or the evaluator.
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from omegaconf import OmegaConf

HISTORY = Path("results/ppo-team-20261220")
OUT = Path("results/ppo-adaptive/reward39")
STEP = 4096
TARGET = 39


class Window(gym.Wrapper):
    """Inside ScalarizeReward, outside CastleRewardShaping. Count vector ticks, not resets."""
    def __init__(self, env, fraction, length):
        super().__init__(env)
        self.tick = 0
        self.fraction = fraction
        self.length = length

    def step(self, action):
        active = self.tick // self.length == TARGET - 1 and self.fraction > 0
        self.tick += 1
        self.env.progress_cap = 3161 if active else None
        obs, rew, term, trunc, info = self.env.step(action)
        if active and self.fraction != 1:
            refund = (1-self.fraction) * info["shaping"][3]
            if refund:
                rew = np.array(rew, copy=True)
                rew[0] += np.float32(refund)
                adjustment = np.array([refund, 0, 0, -refund])
                info["shaping"] += adjustment
                self.env._components += adjustment
                if "episode_shaping" in info:
                    info["episode_shaping"] += adjustment
        return obs, rew, term, trunc, info


def worker(cfg, level, seed, fraction):
    from mario_ppo.env import make_env
    from mario_ppo.wrappers import ScalarizeReward, CastleRewardShaping
    env = make_env(level, seed=seed, **cfg)
    current = env
    while not isinstance(current, ScalarizeReward):
        current = current.env
    if not isinstance(current.env, CastleRewardShaping):
        raise RuntimeError("Unexpected reward wrapper order")
    current.env = Window(current.env, fraction, 256)
    return env


def vector(cfg, level, n, seed, fraction):
    tasks = [functools.partial(worker, cfg, level, seed+i, fraction) for i in range(n)]
    return gym.vector.AsyncVectorEnv(tasks, context="forkserver", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def tensor_hash(values):
    h = hashlib.sha256()
    for v in values:
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_one(folder, fraction, stop):
    import torch
    from mario_ppo import train, ppo
    from scripts.ppo_suite import read_csv, save, digest
    cfg = OmegaConf.load(HISTORY/"4-2-B-s11/config.yaml")
    plan = json.loads((HISTORY/"protocol.json").read_text())
    start = HISTORY/"start.pt"
    if digest(start) != plan["sha256"]["start.pt"]:
        raise ValueError("Transfer checkpoint mismatch")
    cfg.resume = str(start)
    cfg.run_dir = str(folder)
    horizon = cfg.algo.total_steps
    cfg.algo.total_steps = stop*STEP
    cfg.checkpoint_every = 38*STEP
    cfg.eval_episodes = 0
    update, schedule = ppo.ppo_update, ppo.linear_schedule
    history = read_csv(HISTORY/"4-2-B-s11/progress.csv")
    count = 0
    records = []
    envs = None

    def make(*args):
        nonlocal envs
        envs = vector(*args, fraction)
        return envs

    def observe(model, opt, batch, params):
        nonlocal count
        count += 1
        if count == TARGET:
            torch.save(dict(batch=batch, rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                            model=model.state_dict(), optimizer=opt.state_dict()),folder/"before39.pt")
        rec = dict(rollout=count, actions=tensor_hash([batch["actions"]]))
        if count >= 38:
            rec["obs"] = tensor_hash([batch["obs"]])
            rec["advantages"] = tensor_hash([batch["advantages"]])
        first = []
        def grab(optimizer, args, kwargs):
            if not first:
                first.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone())
        handle = opt.register_step_pre_hook(grab) if count == TARGET else None
        try:
            stats = update(model, opt, batch, params)
        finally:
            if handle:
                handle.remove()
        if count == 38:
            # Stats are pickled locally. Resume is by replay from zero, not by reloading the emulator.
            torch.save(dict(torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                            return_rms=envs.get_attr("return_rms"),
                            discounted=envs.get_attr("discounted_reward")), folder/"state38.pt")
        if count == TARGET:
            torch.save(first[0], folder/"gradient.pt")
        rec.update(kl=stats["approx_kl"], model=tensor_hash(model.parameters()))
        records.append(rec)
        save(folder/"updates.json", records)
        if count <= 38:
            for k in ("policy_loss","value_loss","entropy","approx_kl","clipfrac"):
                if round(float(stats[k]),5) != float(history[count-1][k]):
                    raise ValueError(f"Historical B11 mismatch at rollout {count}, {k}")
        return stats

    # Keep the original 1M LR schedule even for the short, 40-rollout test.
    with patch.object(train,"_make_vec_env",make), patch.object(ppo,"ppo_update",observe), \
         patch.object(ppo,"linear_schedule",lambda lr, step, _: schedule(lr,step,horizon)):
        train.train(cfg)
    actual = read_csv(folder/"reward_stats.csv")
    original = read_csv(HISTORY/"4-2-B-s11/reward_stats.csv")
    for i in range(38):
        if actual[i] != original[i]:
            raise ValueError(f"Different rewards at {i+1}")
    withheld = float(actual[38]["withheld_bonus"])
    if abs(withheld-3.77*fraction)>1e-6:
        raise ValueError("Expected intervention missing")
    if any(float(row["withheld_bonus"]) for i,row in enumerate(actual) if i != 38):
        raise ValueError("Intervention outside window")
    return dict(fraction=fraction, withheld=withheld, raw=float(actual[38]["raw_sum"]),
                kl=records[38]["kl"], records=records)


def experiment(root, stop):
    import torch
    from scripts.ppo_suite import save
    if stop < 40 or stop > 75:
        raise ValueError("Choose 40..75 rollouts")
    root.mkdir(parents=True,exist_ok=True)
    runs = {}
    for tag, fraction in [("B",0.), ("B-repeat",0.), ("half",.5), ("cap",1.)]:
        folder=root/tag
        save(root/"status.json",dict(stage="running",tag=tag,stop=stop))
        if (folder/"verified.json").exists():
            result=json.loads((folder/"verified.json").read_text())
            if len(result["records"]) != stop or result["fraction"] != fraction:
                raise ValueError("Existing run has different settings")
        else:
            if folder.exists():
                raise ValueError(f"Keep interrupted run and choose a fresh directory: {folder}")
            result=run_one(folder,fraction,stop)
            save(folder/"verified.json",result)
        if tag != "B":
            ref = runs["B"]["records"]
            current = result["records"]
            if ref[:38] != current[:38] or any(ref[38][k]!=current[38][k] for k in ("actions","obs")):
                raise ValueError("Unmatched state before intervention")
            if tag=="B-repeat" and ref!=current:
                raise ValueError("Repeated controls diverged")
            g0,g1=[torch.load(root/p/"gradient.pt", weights_only=True) for p in ("B",tag)]
            result["gradient_delta_l2"] = float((g1-g0).norm())
            result["gradient_cosine"] = float(torch.nn.functional.cosine_similarity(g0,g1,dim=0))
            result["first_different_action_rollout"] = next((x["rollout"] for x,y in zip(ref,current)
                                                             if x["actions"] != y["actions"]),None)
        runs[tag]=result
        save(root/"comparison.json",{key:{k:v for k,v in r.items() if k!="records"} for key,r in runs.items()})
    save(root/"status.json",dict(stage="complete",stop=stop))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--root", type=Path,default=OUT)
    args.add_argument("--stop",type=int,default=40)
    opts=args.parse_args()
    try:
        experiment(opts.root,opts.stop)
    except Exception as exc:
        from scripts.ppo_suite import save
        save(opts.root/"status.json",dict(stage="error",error=str(exc)))
        raise
