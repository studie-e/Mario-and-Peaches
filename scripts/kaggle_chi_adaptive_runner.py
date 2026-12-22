"""Run the locked short Chi adaptive-PPO comparison inside Kaggle.

This runner is invoked only by the private Kaggle kernel worker. It trains the
15 pre-registered arm/seed jobs and uses the unchanged project evaluator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from mario_ppo.evaluate import evaluate_checkpoint
from scripts.chi_adaptive_train import build_context, run as run_training
from scripts.chi_predictor_loader import sha256_file
from scripts.verify_chi_adaptive_start import verify as verify_start

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "results/ppo-adaptive/chi-verify-20261222/official-protocol.json"
BASE_CONFIG = ROOT / "results/ppo-team-20261220/configs/4-2-B-s11.yaml"
START = ROOT / "tmp/pdfs/chi-adaptive-official/start.pt"
OUT = Path(os.environ.get("CHI_ADAPTIVE_OUT", "/kaggle/working/chi-adaptive-official"))


def _read_last_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return rows[-1] if rows else None


def _variants(protocol):
    return {entry["name"]: entry for entry in protocol["variants"]}


def _arm_config(base, variant, train_seed, run_dir, start):
    cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
    cfg.seed = int(train_seed)
    cfg.resume = str(start)
    cfg.run_dir = str(run_dir)
    cfg.device = "cpu"
    cfg.torch_threads = 2
    cfg.checkpoint_every = 8192
    cfg.eval_episodes = 0
    cfg.eval_max_steps = 3000
    cfg.video = False
    cfg.algo.total_steps = 8192
    if variant["name"] != "ppo_original":
        adaptive = {
            "enabled": True,
            "beta_mode": variant["beta_mode"],
            "aux_coef": 0.0,
        }
        for key in ("beta_value", "predictor_manifest", "beta_min", "beta_max",
                    "beta_shuffle_seed"):
            if key in variant:
                adaptive[key] = variant[key]
        cfg.adaptive = OmegaConf.create(adaptive)
    return cfg


def _summarize(protocol, cells):
    variants = [item["name"] for item in protocol["variants"]]
    seeds = [int(seed) for seed in protocol["training_design"]["train_seeds"]]
    summary = {}
    for name in variants:
        per_seed = {}
        for seed in seeds:
            seed_cells = [cell for cell in cells
                          if cell["variant"] == name and cell["train_seed"] == seed]
            rates = [float(cell["flag_rate"]) for cell in seed_cells]
            per_seed[str(seed)] = {
                "evaluation_seed_rates": {
                    str(cell["evaluation_seed"]): float(cell["flag_rate"])
                    for cell in sorted(seed_cells, key=lambda row: row["evaluation_seed"])
                },
                "mean_over_evaluation_seeds": float(np.mean(rates)),
                "episodes_per_evaluation_seed": int(
                    protocol["evaluation"]["episodes_per_checkpoint_per_validation_seed"]),
            }
        summary[name] = {
            "mean_over_train_seeds": float(np.mean([
                per_seed[str(seed)]["mean_over_evaluation_seeds"] for seed in seeds])),
            "train_seed_means": per_seed,
            "training_replicates": len(seeds),
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true",
                        help="verify all arms/seeds and predictor/start without launching training")
    args = parser.parse_args(argv)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol["status"] != "locked_not_launched" or protocol["training_launched"] is not False:
        raise ValueError("Expected the exact, not-yet-launched official protocol")
    start_check = verify_start(START, PROTOCOL_PATH)
    base = OmegaConf.load(BASE_CONFIG)
    variants = _variants(protocol)

    # Preflight every mode, predictor hash, and the locked seed-dependent shuffle.
    preflight = []
    for seed in protocol["training_design"]["train_seeds"]:
        for name in variants:
            cfg = _arm_config(base, variants[name], seed, OUT / "preflight" / f"{name}-s{seed}", START)
            ctx = build_context(cfg)
            record = {"variant": name, "train_seed": int(seed), "context_built": True}
            if ctx.get("beta_meta"):
                record["beta_mode"] = ctx["beta_meta"]["beta_mode"]
                record["predictor_sha256"] = ctx["beta_meta"].get("predictor", {}).get("model_sha256")
                if name == "shuffled":
                    record["shuffle_scope"] = ctx["beta_fn"].scope
                    record["shuffle_seed_base"] = ctx["beta_fn"].seed
                    expected = 100_000 * int(seed) + int(variants[name]["beta_shuffle_seed"])
                    if ctx["beta_fn"].seed != expected:
                        raise ValueError("Shuffle seed derivation differs from the lock")
            preflight.append(record)
    if len(preflight) != protocol["training_design"]["runs"]:
        raise ValueError("Preflight did not cover all locked arm/seed jobs")
    if args.preflight_only:
        print(json.dumps({
            "preflight_passed": True,
            "training_started": False,
            "train_jobs": len(preflight),
            "start_model_state_sha256": start_check["canonical_model_state_sha256"],
            "predictor_model_sha256": protocol["predictor"]["model_sha256"],
            "preflight": preflight,
        }, indent=2), flush=True)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "official-protocol.json").write_bytes(PROTOCOL_PATH.read_bytes())
    run_records, cells = [], []
    started_all = time.monotonic()
    for train_seed in protocol["training_design"]["train_seeds"]:
        for name, variant in variants.items():
            run_dir = OUT / "runs" / f"{name}-s{train_seed}"
            if run_dir.exists():
                raise FileExistsError(f"Refusing to overwrite existing Kaggle run: {run_dir}")
            cfg = _arm_config(base, variant, train_seed, run_dir, START)
            torch.manual_seed(int(train_seed))
            started = time.monotonic()
            returned = run_training(cfg)
            run_dir = Path(returned)
            checkpoint = run_dir / "checkpoints/step_000008192.pt"
            if not checkpoint.is_file():
                raise RuntimeError(f"Missing final step-8192 checkpoint for {name}-s{train_seed}")
            checkpoint_sha = sha256_file(checkpoint)
            checkpoint_info = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if int(checkpoint_info.get("global_step", -1)) != 8192:
                raise RuntimeError("Final checkpoint global_step is not 8192")
            train_record = {
                "variant": name,
                "train_seed": int(train_seed),
                "global_step": int(checkpoint_info["global_step"]),
                "checkpoint": checkpoint.relative_to(OUT).as_posix(),
                "checkpoint_sha256": checkpoint_sha,
                "train_seconds": round(time.monotonic() - started, 2),
                "last_progress_row": _read_last_csv(run_dir / "progress.csv"),
                "start_model_state_sha256": start_check["canonical_model_state_sha256"],
            }
            run_records.append(train_record)
            (run_dir / "kaggle-run.json").write_text(
                json.dumps(train_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("TRAIN COMPLETE", name, train_seed, checkpoint_sha, flush=True)

            for eval_seed in protocol["evaluation"]["validation_seeds"]:
                eval_out = OUT / "evaluation" / f"{name}-s{train_seed}-e{eval_seed}.json"
                eval_out.parent.mkdir(parents=True, exist_ok=True)
                result = evaluate_checkpoint(
                    str(checkpoint), level="4-2", episodes=int(
                        protocol["evaluation"]["episodes_per_checkpoint_per_validation_seed"]),
                    seed=int(eval_seed), max_steps=int(
                        protocol["evaluation"]["max_agent_steps_per_episode"]), out=eval_out)
                actual_steps = int(sum(result["steps"]) + sum(result["noop_steps"]))
                cell = {
                    "variant": name,
                    "train_seed": int(train_seed),
                    "evaluation_seed": int(eval_seed),
                    "episodes": int(result["episodes"]),
                    "wins": int(round(float(result["flag_rate"]) * int(result["episodes"]))),
                    "flag_rate": float(result["flag_rate"]),
                    "mean_x_pos": float(result["mean_x_pos"]),
                    "actual_validation_steps_including_noop": actual_steps,
                    "checkpoint_sha256": checkpoint_sha,
                    "evaluation_file": eval_out.relative_to(OUT).as_posix(),
                }
                cells.append(cell)
                print("EVAL", name, train_seed, eval_seed, cell["wins"], "/",
                      cell["episodes"], "steps", actual_steps, flush=True)

            partial = {
                "status": "running",
                "completed_runs": len(run_records),
                "expected_runs": protocol["training_design"]["runs"],
                "completed_eval_cells": len(cells),
                "runs": run_records,
                "evaluation_cells": cells,
            }
            (OUT / "progress-manifest.json").write_text(
                json.dumps(partial, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    final = {
        "kind": "official_short_comparison_results",
        "protocol": "official-protocol.json",
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "all_runs_complete": len(run_records) == protocol["training_design"]["runs"],
        "test_labels_used": False,
        "training_steps_total": sum(item["global_step"] for item in run_records),
        "evaluation_cells": cells,
        "summary": _summarize(protocol, cells),
        "train_runs": run_records,
        "preflight": preflight,
        "start_verification": start_check,
        "host": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "total_wall_seconds": round(time.monotonic() - started_all, 2),
        "interpretation_limit": protocol["reporting_rules"]["interpretation"],
    }
    (OUT / "official-results.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("OFFICIAL COMPARISON COMPLETE", json.dumps({
        "runs": len(run_records),
        "train_steps": final["training_steps_total"],
        "evaluation_cells": len(cells),
        "test_labels_used": False,
        "total_wall_seconds": final["total_wall_seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()
