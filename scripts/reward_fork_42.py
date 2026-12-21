"""Replay B from step zero. Intervene once at the recorded first cap event."""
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
TARGETS = {11: 39, 22: 61}


def check_update(rec, stats, expected, reference=None):
    """Keep the original CSV precision. Exact action and weight hashes take precedence."""
    errors = {}
    if reference is not None:
        for key in ("actions", "model"):
            if rec[key] != reference[key]:
                errors[key] = dict(expected=reference[key], actual=rec[key])
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"):
        if round(float(stats[key]), 5) != float(expected[key]):
            errors[key] = dict(expected=float(expected[key]), actual=float(stats[key]))
    return errors


class Window(gym.Wrapper):
    """Inside ScalarizeReward, outside CastleRewardShaping. Count vector ticks, not resets."""
    def __init__(self, env, fraction, length, target=39):
        super().__init__(env)
        self.target = target
        self.tick = 0
        self.fraction = fraction
        self.length = length

    def step(self, action):
        active = self.tick // self.length == self.target - 1 and self.fraction > 0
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


def worker(cfg, level, seed, fraction, target):
    from mario_ppo.env import make_env
    from mario_ppo.wrappers import ScalarizeReward, CastleRewardShaping
    env = make_env(level, seed=seed, **cfg)
    current = env
    while not isinstance(current, ScalarizeReward):
        current = current.env
    if not isinstance(current.env, CastleRewardShaping):
        raise RuntimeError("Unexpected reward wrapper order")
    current.env = Window(current.env, fraction, 256, target)
    return env


def vector(cfg, level, n, seed, fraction):
    tasks = [functools.partial(worker, cfg, level, seed+i, fraction, TARGETS[seed]) for i in range(n)]
    return gym.vector.AsyncVectorEnv(tasks, context="forkserver", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def tensor_hash(values):
    h = hashlib.sha256()
    for v in values:
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_one(folder, fraction, stop, seed=11):
    import torch
    from mario_ppo import train, ppo
    from scripts.ppo_suite import read_csv, save, digest
    target = TARGETS[seed]
    idx = target - 1
    source = HISTORY/f"4-2-B-s{seed}"
    cfg = OmegaConf.load(source/"config.yaml")
    if (cfg.seed, cfg.algo.num_envs, cfg.algo.num_steps) != (seed, 16, 256):
        raise ValueError("Unexpected seed or rollout dimensions")
    plan = json.loads((HISTORY/"protocol.json").read_text())
    start = HISTORY/"start.pt"
    if digest(start) != plan["sha256"]["start.pt"]:
        raise ValueError("Transfer checkpoint mismatch")
    cfg.resume = str(start)
    cfg.run_dir = str(folder)
    horizon = cfg.algo.total_steps
    cfg.algo.total_steps = stop*STEP
    cfg.checkpoint_every = idx*STEP
    cfg.eval_episodes = 0
    update, schedule = ppo.ppo_update, ppo.linear_schedule
    history = read_csv(source/"progress.csv")
    reference = source/"reference_updates.json"
    known = json.loads(reference.read_text()) if reference.exists() else []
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
        if count == target:
            torch.save(dict(batch=batch, rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                            model=model.state_dict(), optimizer=opt.state_dict()),folder/f"before{target}.pt")
        rec = dict(rollout=count, actions=tensor_hash([batch["actions"]]))
        if count >= idx:
            rec["obs"] = tensor_hash([batch["obs"]])
            rec["advantages"] = tensor_hash([batch["advantages"]])
        first = []
        def grab(optimizer, args, kwargs):
            if not first:
                first.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone())
        handle = opt.register_step_pre_hook(grab) if count == target else None
        try:
            stats = update(model, opt, batch, params)
        finally:
            if handle:
                handle.remove()
        if count == idx:
            # Stats are pickled locally. Resume is by replay from zero, not by reloading the emulator.
            torch.save(dict(torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                            return_rms=envs.get_attr("return_rms"),
                            discounted=envs.get_attr("discounted_reward")), folder/f"state{idx}.pt")
        if count == target:
            torch.save(first[0], folder/"gradient.pt")
        rec.update(kl=stats["approx_kl"], model=tensor_hash(model.parameters()))
        records.append(rec)
        save(folder/"updates.json", records)
        if count < target:
            errors = check_update(rec, stats, history[count-1], known[count-1] if count <= len(known) else None)
            if errors:
                save(folder/"mismatch.json", dict(rollout=count, errors=errors, record=rec))
                raise ValueError(f"Historical B{seed} mismatch at rollout {count}: {errors}")
        return stats

    # Keep the original 1M LR schedule even for the short, 40-rollout test.
    with patch.object(train,"_make_vec_env",make), patch.object(ppo,"ppo_update",observe), \
         patch.object(ppo,"linear_schedule",lambda lr, step, _: schedule(lr,step,horizon)):
        train.train(cfg)
    actual = read_csv(folder/"reward_stats.csv")
    original = read_csv(source/"reward_stats.csv")
    for i in range(idx):
        if actual[i] != original[i]:
            raise ValueError(f"Different rewards at {i+1}")
    withheld = float(actual[idx]["withheld_bonus"])
    if abs(withheld-3.77*fraction)>1e-6:
        raise ValueError("Expected intervention missing")
    if any(float(row["withheld_bonus"]) for i,row in enumerate(actual) if i != idx):
        raise ValueError("Intervention outside window")
    return dict(seed=seed, target=target, fraction=fraction, withheld=withheld, raw=float(actual[idx]["raw_sum"]),
                kl=records[idx]["kl"], records=records)


def experiment(root, stop, seed=11):
    import torch
    from scripts.ppo_suite import save
    target = TARGETS[seed]
    idx = target - 1
    if stop < target + 1 or stop > 75:
        raise ValueError(f"Choose {target + 1}..75 rollouts")
    root.mkdir(parents=True,exist_ok=True)
    runs = {}
    for tag, fraction in [("B",0.), ("B-repeat",0.), ("half",.5), ("cap",1.)]:
        folder=root/tag
        save(root/"status.json",dict(stage="running",tag=tag,stop=stop,seed=seed,target=target))
        if (folder/"verified.json").exists():
            result=json.loads((folder/"verified.json").read_text())
            if (len(result["records"]) != stop or result["fraction"] != fraction
                    or result.get("seed", 11) != seed or result.get("target", 39) != target):
                raise ValueError("Existing run has different settings")
        else:
            if folder.exists():
                raise ValueError(f"Keep interrupted run and choose a fresh directory: {folder}")
            result=run_one(folder,fraction,stop,seed)
            save(folder/"verified.json",result)
        if tag != "B":
            ref = runs["B"]["records"]
            current = result["records"]
            if ref[:idx] != current[:idx] or any(ref[idx][k]!=current[idx][k] for k in ("actions","obs")):
                raise ValueError("Unmatched state before intervention")
            if tag=="B-repeat" and ref!=current:
                raise ValueError("Repeated controls diverged")
            # Accumulate over millions of coordinates in float64 to avoid cosines above 1.
            g0,g1=[torch.load(root/p/"gradient.pt", weights_only=True).double() for p in ("B",tag)]
            result["gradient_delta_l2"] = float((g1-g0).norm())
            result["gradient_cosine"] = float(torch.nn.functional.cosine_similarity(g0,g1,dim=0))
            result["first_different_action_rollout"] = next((x["rollout"] for x,y in zip(ref,current)
                                                             if x["actions"] != y["actions"]),None)
        runs[tag]=result
        save(root/"comparison.json",{key:{k:v for k,v in r.items() if k!="records"} for key,r in runs.items()})
    save(root/"status.json",dict(stage="complete",stop=stop,seed=seed,target=target))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--root", type=Path)
    args.add_argument("--seed",type=int,choices=tuple(TARGETS),default=11)
    args.add_argument("--stop",type=int)
    opts=args.parse_args()
    opts.root = opts.root or OUT.with_name(f"reward{TARGETS[opts.seed]}")
    if opts.stop is None:
        opts.stop = TARGETS[opts.seed]+1
    try:
        experiment(opts.root,opts.stop,opts.seed)
    except Exception as exc:
        from scripts.ppo_suite import save
        if opts.root.exists():
            save(opts.root/"status.json",dict(stage="error",seed=opts.seed,error=str(exc)))
        raise
