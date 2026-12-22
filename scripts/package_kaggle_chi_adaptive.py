"""Package Hien's verified round-3 inputs for a private Kaggle run.

This prepares local upload folders only; it does not upload data or launch jobs.
Use the provided Hien-Chi-PPO-Round3-Inputs.zip as the source of truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = ROOT / "Hien-Chi-PPO-Round3-Inputs.zip"
DEFAULT_OUT = Path("tmp/pdfs/chi-adaptive-kaggle-official-20261222-r3")
KAGGLE_USER = "lhngphngchi"
SLUG = "chi-adaptive-ppo-official-20261222"
DATASET_ID = f"{KAGGLE_USER}/{SLUG}"
KERNEL_ID = f"{KAGGLE_USER}/{SLUG}"
PROTOCOL = "results/ppo-adaptive/chi-verify-20261222/official-protocol.json"
START = "tmp/pdfs/chi-adaptive-official/start.pt"

PACKAGES = {
    "torch": "2.15.0+cpu",
    "gymnasium": "1.4.0",
    "mo-gymnasium": "1.3.2",
    "numpy": "1.26.4",
    "nes-py": "8.2.1",
    "opencv-python-headless": "4.11.0.86",
    "scikit-learn": "1.9.0",
    "joblib": "1.6.0",
    "omegaconf": "2.4.0",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _verify_zip(source):
    with zipfile.ZipFile(source) as bundle:
        names = set(bundle.namelist())
        required = {"SHA256SUMS", "README.txt", "commands.txt", PROTOCOL, START,
                    "best_models/1-4/selected-20261204/checkpoint.pt"}
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"Hien's input bundle is missing required files: {missing}")
        checksums = {}
        for line in bundle.read("SHA256SUMS").decode("utf-8").splitlines():
            digest, relative = line.split(None, 1)
            checksums[relative.strip()] = digest
        errors = []
        for relative, expected in checksums.items():
            if relative not in names:
                errors.append(f"missing:{relative}")
            elif _sha(bundle.read(relative)) != expected.lower():
                errors.append(f"sha256:{relative}")
        if errors:
            raise ValueError(f"Hien input checksum manifest failed: {errors}")
        input_hash = _sha(Path(source).read_bytes())
        protocol = json.loads(bundle.read(PROTOCOL))
        if protocol.get("status") != "locked_not_launched" or protocol.get("training_launched"):
            raise ValueError("Input protocol is not locked and unlaunched")
        if protocol["training_design"]["runs"] != 15:
            raise ValueError("Expected the locked 15-run design")
        start_sha = _sha(bundle.read(START))
        if start_sha != protocol["shared_start"]["team_start_pt"]["previously_locked_sha256"]:
            raise ValueError("Provided shared start does not match the recorded SHA-256")
        # Enforce no Wave 1 labels/actions: only frozen predictor artifacts are included.
        forbidden = [name for name in names if name.startswith("results/ppo-adaptive/hien-v2/wave1/test/")
                     or name.endswith("/test/branches.csv") or name.endswith("/test/metrics.csv")]
        if forbidden:
            raise ValueError(f"Input bundle contains private test labels: {forbidden}")
        blind = bundle.read("results/ppo-adaptive/hien-v2/wave1/linh/blind-test/predictions.csv")
        if b"label" in blind.splitlines()[0].lower():
            raise ValueError("Blind prediction artifact unexpectedly contains labels")
        return bundle, checksums, protocol, input_hash, start_sha


def _safe_extract(bundle, destination):
    root = destination.resolve()
    for member in bundle.infolist():
        path = (destination / member.filename).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"Unsafe path in input archive: {member.filename}")
        if member.is_dir():
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.read(member.filename))


def _inventory(folder):
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = _sha(path.read_bytes())
    return result


def _validate_start(repo, protocol):
    import torch

    start_path = repo / START
    source_path = repo / protocol["shared_start"]["source_checkpoint"]
    if _sha(start_path.read_bytes()) != protocol["shared_start"]["team_start_pt"]["previously_locked_sha256"]:
        raise ValueError("Included start checkpoint hash mismatch")
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    start = torch.load(start_path, map_location="cpu", weights_only=False)
    if int(start["global_step"]) != 0 or int(source["global_step"]) != 3_002_368:
        raise ValueError("Unexpected source/derived global_step")
    if start.get("nguon") != protocol["shared_start"]["source_checkpoint"]:
        raise ValueError("Start checkpoint provenance mismatch")
    if start["optimizer"].get("state"):
        raise ValueError("Provided start optimizer is not fresh")
    if set(start["model"]) != set(source["model"]):
        raise ValueError("Start model state keys differ from pinned source")
    if any(not torch.equal(start["model"][key], source["model"][key]) for key in source["model"]):
        raise ValueError("Start model weights differ from pinned source")


def prepare(source=DEFAULT_INPUTS, out=DEFAULT_OUT):
    source, out = Path(source), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty package directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    dataset_dir, kernel_dir = out / "dataset", out / "kernel"
    repo = dataset_dir / "chi-adaptive-repo"
    repo.mkdir(parents=True)
    with zipfile.ZipFile(source) as bundle:
        _, zip_checksums, protocol, input_hash, start_sha = _verify_zip(source)
        _safe_extract(bundle, repo)

    # Add only the reviewed Kaggle runner; model/PPO/predictor/protocol inputs above
    # are kept byte-identical to Hien's checksum-pinned bundle.
    runner = repo / "scripts/kaggle_chi_adaptive_runner.py"
    shutil.copy2(ROOT / "scripts/kaggle_chi_adaptive_runner.py", runner)
    runner_sha = _sha(runner.read_bytes())
    if runner_sha == "":
        raise AssertionError("unreachable empty runner hash")
    _validate_start(repo, protocol)
    inventory = _inventory(repo)
    for relative, expected in zip_checksums.items():
        if inventory.get(relative) != expected:
            raise ValueError(f"Extracted file differs from Hien's checksum: {relative}")

    manifest = {
        "format": "chi-adaptive-kaggle-inputs-v2",
        "source_zip": source.name,
        "source_zip_sha256": input_hash,
        "source_git_commit": "bc4d075",
        "dataset_id": DATASET_ID,
        "kernel_id": KERNEL_ID,
        "repo_root": "chi-adaptive-repo",
        "repo_files_sha256": inventory,
        "official_protocol_sha256": inventory[PROTOCOL],
        "start_checkpoint_sha256": start_sha,
        "predictor_sha256": "15eec777c2d1477ed40c67f471dbc72951bee2dff39ceec2c753497ac08c7a7c",
        "runner_sha256": runner_sha,
        "packages": PACKAGES,
        "contains_wave1_test_labels": False,
        "training_launched": False,
    }
    (dataset_dir / "artifact-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dataset_dir / "README.md").write_text(
        f"Private, checksum-verified Kaggle inputs from `{source.name}`. "
        "Includes the pinned shared start and frozen predictor; excludes Wave 1 test labels. "
        "Training is performed only by the attached private kernel.\n",
        encoding="utf-8")
    (dataset_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": "Hien Chi PPO Round 3 Inputs 2026-12-22",
        "id": DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    kernel_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/kaggle_chi_adaptive_worker.py", kernel_dir / "train.py")
    metadata = {
        "id": KERNEL_ID,
        "title": "Chi Adaptive PPO Official Short Run 2026-12-22",
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET_ID],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compile((kernel_dir / "train.py").read_text(encoding="utf-8"),
            str(kernel_dir / "train.py"), "exec")
    return {
        "output": out.as_posix(),
        "dataset_dir": dataset_dir.as_posix(),
        "kernel_dir": kernel_dir.as_posix(),
        "source_zip_sha256": input_hash,
        "source_files_verified": len(zip_checksums),
        "bundled_repo_files": len(inventory),
        "start_checkpoint_sha256": start_sha,
        "start_step": 0,
        "source_commit": "bc4d075",
        "dataset_id": DATASET_ID,
        "kernel_id": KERNEL_ID,
        "private": True,
        "training_started": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.source, args.out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
