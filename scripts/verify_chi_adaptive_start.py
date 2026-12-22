"""Verify the shared derived start checkpoint against Chi's locked protocol.

The check is semantic (model tensors, reset step, fresh Adam state), so it is
stable across torch.save archive-name/serializer differences. It does not write
or alter any checkpoint.

    python -m scripts.verify_chi_adaptive_start tmp/pdfs/chi-adaptive-official/start.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from scripts.chi_predictor_loader import sha256_file

PROTOCOL = Path("results/ppo-adaptive/chi-verify-20261222/official-protocol.json")


def canonical_model_state_sha256(state_dict):
    digest = hashlib.sha256()
    for key, value in state_dict.items():
        tensor = value.detach().cpu().contiguous()
        array = tensor.numpy()
        if array.dtype.byteorder == ">" or (
                array.dtype.byteorder == "=" and sys.byteorder == "big"):
            array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def verify(start_path, protocol_path=PROTOCOL):
    start_path, protocol_path = Path(start_path), Path(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    lock = protocol["shared_start"]
    source_path = Path(lock["source_checkpoint"])
    source_sha = sha256_file(source_path)
    if source_sha != lock["source_sha256"]:
        raise ValueError(f"Pinned source SHA-256 mismatch: {source_sha}")
    base_config_sha = sha256_file(protocol["base_config"]["path"])
    if base_config_sha != protocol["base_config"]["sha256"]:
        raise ValueError(f"Pinned base-config SHA-256 mismatch: {base_config_sha}")

    source = torch.load(source_path, map_location="cpu", weights_only=False)
    start = torch.load(start_path, map_location="cpu", weights_only=False)
    if int(source["global_step"]) != int(lock["source_global_step"]):
        raise ValueError("Pinned source global_step mismatch")
    if int(start.get("global_step", -1)) != int(lock["derived_global_step"]):
        raise ValueError("Derived start global_step must be zero")
    if str(start.get("nguon", "")) != str(lock["source_checkpoint"]):
        raise ValueError("Derived start provenance does not name the pinned source")
    source_model_hash = canonical_model_state_sha256(source["model"])
    start_model_hash = canonical_model_state_sha256(start["model"])
    expected_model_hash = lock["canonical_model_state_sha256"]
    if source_model_hash != expected_model_hash or start_model_hash != expected_model_hash:
        raise ValueError(
            f"Model-state hash mismatch: source={source_model_hash}, start={start_model_hash}")
    optimizer = start.get("optimizer", {})
    if optimizer.get("state"):
        raise ValueError("Derived start optimizer must be fresh (empty state)")
    # Config YAML is pinned separately; use the source checkpoint's Adam defaults,
    # which scripts.chuyen_giao uses when it creates the fresh optimizer.
    source_algo = source["config"]["algo"]
    if not optimizer.get("param_groups"):
        raise ValueError("Derived start optimizer is missing its Adam parameter group")
    group = optimizer["param_groups"][0]
    if float(group["lr"]) != float(source_algo["lr"]) or \
            float(group["eps"]) != float(source_algo["adam_eps"]):
        raise ValueError("Fresh Adam parameter group differs from the pinned source defaults")

    return {
        "all_passed": True,
        "start_path": start_path.as_posix(),
        "start_file_sha256": sha256_file(start_path),
        "source_sha256": source_sha,
        "base_config_sha256": base_config_sha,
        "source_global_step": int(source["global_step"]),
        "derived_global_step": int(start["global_step"]),
        "canonical_model_state_sha256": start_model_hash,
        "optimizer_state_entries": len(optimizer["state"]),
        "optimizer_lr": float(group["lr"]),
        "optimizer_eps": float(group["eps"]),
        "checkpoint_written": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=Path, help="derived start checkpoint to verify")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.start, args.protocol), indent=2))


if __name__ == "__main__":
    main()
