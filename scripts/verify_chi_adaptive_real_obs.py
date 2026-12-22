"""Verify the frozen V2 predictor on real uint8 probe images and one PPO update.

This is an input-path integration check, not a training result. It reads only the
``images`` array from the pinned probe archive; it never accesses its labels and
does not save or alter a checkpoint.

    python -m scripts.verify_chi_adaptive_real_obs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mario_ppo.evaluate import load_model
from mario_ppo.ppo_adaptive import adaptive_ppo_update
from scripts.chi_predictor_loader import load_frozen_predictor, sha256_file

DEFAULT_MANIFEST = Path("results/ppo-adaptive/chi-verify-20261222/linh-v2-manifest.json")
DEFAULT_OBS = Path("results/ppo-team-20261220/observations.npz")
DEFAULT_ENCODER = Path("best_models/1-4/selected-20261204/checkpoint.pt")
DEFAULT_OUT = Path(
    "results/ppo-adaptive/chi-verify-20261222/real-image-input-verify.json")
OBS_SHA256 = "213957c7a76274549cb65e0bf92933063e75d5aabeee19de849bb2e8797c0014"
TOLERANCE = 1e-6


def verify(manifest=DEFAULT_MANIFEST, obs_path=DEFAULT_OBS, encoder_path=DEFAULT_ENCODER,
           out=DEFAULT_OUT):
    manifest, obs_path, encoder_path = map(Path, (manifest, obs_path, encoder_path))
    obs_sha = sha256_file(obs_path)
    if obs_sha != OBS_SHA256:
        raise ValueError(f"Probe archive SHA-256 mismatch: {obs_sha}")

    # Deliberately load only images; the archive's labels array is never accessed.
    with np.load(obs_path, allow_pickle=False) as archive:
        images = np.asarray(archive["images"])
    if images.dtype != np.uint8 or images.shape != (6, 4, 84, 84):
        raise ValueError(f"Expected six uint8 (4,84,84) images, got {images.shape} {images.dtype}")
    obs = torch.as_tensor(images)

    predictor = load_frozen_predictor(manifest)
    if predictor.predict_features is None:
        raise ValueError("Expected the V2 predictor with a raw-feature interface")
    if sha256_file(encoder_path) != predictor.metadata["encoder_sha256"]:
        raise ValueError("Explicit encoder does not match the predictor's pinned encoder")
    image_u = predictor(obs)
    if image_u.shape != (len(obs),) or image_u.requires_grad:
        raise ValueError("Image predictor returned an invalid or differentiable score")

    # Independently expose the pinned encoder's raw features, then compare the
    # feature API with the lazy encoder path used by rollout observations.
    reference_model, source_ck = load_model(encoder_path, device="cpu")
    if int(source_ck["global_step"]) != 3_002_368:
        raise ValueError("Unexpected frozen encoder source checkpoint")
    reference_encoder = reference_model.encoder.eval().requires_grad_(False)
    with torch.no_grad():
        raw_features = reference_encoder(obs.float() / 255.0)
        feature_u = predictor.predict_features(raw_features)
    max_diff = float((image_u - feature_u).abs().max().item())
    if max_diff > TOLERANCE:
        raise RuntimeError(f"obs -> encoder -> predictor differs from feature path by {max_diff}")

    # Exercise the real PPO update wrapper with these uint8 images. The action,
    # advantages, and returns below are interface inputs only, not game outcomes.
    model, _ = load_model(encoder_path, device="cpu")
    model.train()
    with torch.no_grad():
        logits, values = model(obs)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.probs.argmax(dim=-1)
        old_logp = dist.log_prob(actions)
    advantages = torch.linspace(-1.0, 1.0, len(obs), dtype=values.dtype)
    batch = {
        "obs": obs,
        "actions": actions,
        "old_logp": old_logp,
        "old_values": values.detach(),
        "advantages": advantages,
        "returns": values.detach() + advantages,
    }
    cfg = SimpleNamespace(
        clip_coef=0.2, vf_coef=0.25, ent_coef=0.01, norm_adv=True,
        clip_vloss=False, update_epochs=1, num_minibatches=2,
        max_grad_norm=0.5, target_kl=None, aux_coef=0.0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    update_stats = adaptive_ppo_update(
        model, optimizer, batch, cfg, u_predictor=predictor)
    if update_stats["minibatch_updates"] != 2:
        raise RuntimeError("The image-input check did not complete both PPO minibatches")
    if not all(np.isfinite(value) for value in update_stats.values()):
        raise RuntimeError("PPO update produced non-finite statistics")
    beta_mean = float(update_stats["beta_mean"])
    if not 0.003 - 1e-7 <= beta_mean <= 0.03 + 1e-7:
        raise RuntimeError("PPO update beta is outside the V2 bounds")

    result = {
        "kind": "interface_check_only_not_training_result",
        "all_passed": True,
        "observations": {
            "path": obs_path.as_posix(),
            "sha256": obs_sha,
            "source": "six pinned real PPO probe observations; not Wave 1 states",
            "count": len(obs),
            "dtype": str(obs.dtype),
            "shape_per_observation": list(obs.shape[1:]),
            "labels_accessed": False,
        },
        "predictor": {
            "format": predictor.metadata["format"],
            "model_sha256": predictor.metadata["model_sha256"],
            "encoder_sha256": predictor.metadata["encoder_sha256"],
            "u_shape": list(image_u.shape),
            "u_min": float(image_u.min()),
            "u_max": float(image_u.max()),
            "image_path_vs_raw_feature_path_max_abs_diff": max_diff,
            "frozen_encoder_requires_grad": any(
                parameter.requires_grad for parameter in reference_encoder.parameters()),
        },
        "ppo_update_interface": {
            "used_real_uint8_images": True,
            "minibatches": update_stats["minibatch_updates"],
            "learned_beta_mean": beta_mean,
            "statistics_finite": True,
            "checkpoint_written": False,
            "actions_or_rewards_are_experimental_results": False,
        },
        "test_labels_used": False,
    }
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--obs-npz", type=Path, default=DEFAULT_OBS)
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = verify(args.manifest, args.obs_npz, args.encoder, args.out)
    print(json.dumps({
        "out": args.out.as_posix(),
        "all_passed": result["all_passed"],
        "image_path_vs_raw_feature_path_max_abs_diff":
            result["predictor"]["image_path_vs_raw_feature_path_max_abs_diff"],
        "ppo_update_minibatches": result["ppo_update_interface"]["minibatches"],
        "test_labels_used": result["test_labels_used"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
