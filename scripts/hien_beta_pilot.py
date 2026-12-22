"""Isolated PPO pilot for Chi and Hien. Existing PPO entry points are unchanged."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from mario_ppo import ppo, train
from mario_ppo.evaluate import evaluate_checkpoint, load_model

ORIGINAL_LOSS = ppo.ppo_loss
ORIGINAL_UPDATE = ppo.ppo_update
ARMS = ("fixed", "adaptive", "shuffled")
SEEDS = (711, 712, 713)
VALIDATION = 8102


def portable_score(x, weights):
    """Apply frozen train-only scaler, ReLU and logistic head from Linh's MLP."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 512 or not np.isfinite(x).all():
        raise ValueError("Expected N x 512 finite CNN features")
    z = np.subtract(x, weights["mean"], dtype=np.float64).astype(np.float32)
    z = (z / weights["scale"]).astype(np.float32)
    h = np.maximum(0, z @ weights["w1"] + weights["b1"])
    logits = (h @ weights["w2"] + weights["b2"]).ravel()
    return np.exp(-np.logaddexp(0.0, -logits))


def coefficients(scores, arm, seed, step):
    if not torch.isfinite(scores).all() or scores.ndim != 1 or (scores < 0).any() or (scores > 1).any():
        raise ValueError("u(s) must be a finite probability vector")
    beta = 0.003 + 0.027 * scores.detach()
    if arm == "shuffled":
        # One permutation per rollout, independent of sampling actions and minibatches.
        g = torch.Generator(device=beta.device).manual_seed(100000 * seed + step)
        return beta[torch.randperm(len(beta), generator=g, device=beta.device)]
    if arm == "fixed":
        return torch.full_like(beta, 0.01)
    if arm != "adaptive":
        raise ValueError(arm)
    return beta


def weighted_loss(new_logp, entropy, values, batch, cfg):
    beta = batch.get("beta")
    if beta is None:
        return ORIGINAL_LOSS(new_logp, entropy, values, batch, cfg)
    if beta.shape != entropy.shape or not torch.isfinite(beta).all():
        raise ValueError("beta and entropy must align")
    if torch.all(beta == cfg.ent_coef):
        return ORIGINAL_LOSS(new_logp, entropy, values, batch, cfg)
    # The unclipped policy/value terms are implemented once, in the official PPO.
    no_ent = OmegaConf.merge(cfg, {"ent_coef": 0.0})
    base, stats = ORIGINAL_LOSS(new_logp, entropy, values, batch, no_ent)
    return base - (beta.detach() * entropy).mean(), stats


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def fit(arm, seed, output, encoder, weights, steps=8192, episodes=20):
    start = time.monotonic()
    source = "inputs/source.pt"
    ck = torch.load(source, map_location="cpu", weights_only=True)
    config = OmegaConf.create(ck["config"])
    if config.level != "4-2" or ck["global_step"] != 503808:
        raise ValueError("Expected 503808-step C11")
    run = output / arm
    run.mkdir()
    end = ck["global_step"] + steps
    config.update(
        {
            "run_dir": str(run),
            "resume": source,
            "device": "cpu",
            "torch_threads": 1,
            "seed": seed,
            "checkpoint_every": end,
            "eval_episodes": 0,
            "video": False,
        }
    )
    config.algo.update(
        {
            "num_envs": 4,
            "num_steps": 256,
            "num_minibatches": 8,
            "update_epochs": 4,
            "lr": 1.0e-5,
            "anneal_lr": False,
            "total_steps": end,
            "ent_coef": 0.01,
            "target_kl": None,
        }
    )
    logs = []

    def update(model, opt, batch, params):
        idx = len(logs) + 1
        obs = batch["obs"]
        with torch.no_grad():
            feats = torch.cat([encoder(t.float() / 255.0) for t in obs.split(128)])
            u = torch.as_tensor(portable_score(feats.numpy(), weights), dtype=torch.float32)
            beta = coefficients(u, arm, seed, idx)
        if arm == "fixed":
            stats = ORIGINAL_UPDATE(model, opt, batch, params)
        else:
            with patch.object(ppo, "ppo_loss", weighted_loss):
                stats = ORIGINAL_UPDATE(model, opt, dict(batch, beta=beta), params)
        if not all(np.isfinite(v) for v in stats.values()):
            raise ArithmeticError("Non-finite update")
        logs.append(
            dict(
                step=idx,
                obs=tensor_hash(obs),
                actions=tensor_hash(batch["actions"]),
                beta_mean=beta.mean().item(),
                beta_std=beta.std().item(),
                beta_quantiles=beta.quantile(torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])).tolist(),
                multiset=tensor_hash(beta.sort().values),
                **stats,
            )
        )
        (run / "updates.json").write_text(json.dumps(logs, indent=2))
        return stats

    with patch.object(ppo, "ppo_update", update):
        train.train(config)
    checkpoint = run / "checkpoints" / f"step_{end:09d}.pt"
    if len(logs) * 1024 != steps or not checkpoint.exists():
        raise RuntimeError("Invalid PPO budget")
    elapsed = time.monotonic() - start
    result = evaluate_checkpoint(
        str(checkpoint),
        level="4-2",
        seed=VALIDATION,
        episodes=episodes,
        max_steps=3000,
        out=run / "validation.json",
    )
    report = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "updates": sum(m["minibatch_updates"] for m in logs),
        "train_s": elapsed,
        "eval_s": time.monotonic() - start - elapsed,
        "episodes": episodes,
        "validation_steps": sum(result["steps"]) + sum(result["noop_steps"]),
        "wins": round(result["flag_rate"] * episodes),
        "flag_rate": result["flag_rate"],
        "x_mean": result["mean_x_pos"],
        "validation_seed": VALIDATION,
    }
    print("Arm complete", report, flush=True)
    return report, logs[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out / str(args.seed)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    encoder = load_model("inputs/encoder.pt")[0].encoder.eval().requires_grad_(False)
    with np.load("predictor.npz", allow_pickle=False) as f:
        weights = dict(f)
    if str(weights["feature_version"]) != hashlib.sha256(Path("inputs/encoder.pt").read_bytes()).hexdigest():
        raise ValueError("Encoder mismatch")
    results, first = [], []
    for arm in ARMS:
        print("Starting", args.seed, arm, flush=True)
        report, initial = fit(arm, args.seed, out, encoder, weights)
        results.append(report)
        first.append(initial)
        (out / "summary.json").write_text(json.dumps(results, indent=2))
    if len({(r["obs"], r["actions"]) for r in first}) != 1 or first[1]["multiset"] != first[2]["multiset"]:
        raise ValueError("Unpaired first rollout")
    print("Paired pilot verified", args.seed, flush=True)


if __name__ == "__main__":
    main()
