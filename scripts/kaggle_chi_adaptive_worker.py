"""Private Kaggle entry point for the locked Chi adaptive-PPO comparison."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

MANIFEST_NAME = "artifact-manifest.json"
REPO_NAME = "chi-adaptive-repo"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def _input_root():
    base = Path("/kaggle/input")
    matches = [path for path in base.iterdir()
               if path.is_dir() and (path / MANIFEST_NAME).is_file()
               and ((path / REPO_NAME).is_dir() or (path / f"{REPO_NAME}.zip").is_file())]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one attached round-3 input dataset, found {matches}")
    return matches[0]


def _materialize_repo(source, destination, manifest):
    unpacked = source / manifest["repo_root"]
    if unpacked.is_dir():
        shutil.copytree(unpacked, destination)
        return
    archive = source / f"{REPO_NAME}.zip"
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = Path(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe repository path in Kaggle input: {member.filename}")
            if name.parts and name.parts[0] == REPO_NAME:
                name = Path(*name.parts[1:])
            if not name.parts:
                continue
            path = (destination / name).resolve()
            if path != root and root not in path.parents:
                raise ValueError(f"Repository path escapes extraction root: {member.filename}")
            if member.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bundle.read(member.filename))


def _install_python(temp):
    uv = shutil.which("uv")
    if not uv:
        tool = temp / "uv-tool"
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target",
                        str(tool), "uv"], check=True)
        uv = str(tool / "bin" / "uv")
    venv = temp / "venv"
    subprocess.run([uv, "venv", "--python", "3.12", str(venv)], check=True)
    python = str(venv / "bin" / "python")
    subprocess.run([uv, "pip", "install", "--python", python, "torch==2.15.0+cpu",
                    "--index", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([uv, "pip", "install", "--python", python,
                    "numpy==1.26.4", "gymnasium==1.4.0", "mo-gymnasium==1.3.2",
                    "gym-super-mario-bros==7.4.0", "nes-py==8.2.1",
                    "opencv-python-headless==4.11.0.86", "omegaconf==2.4.0",
                    "scikit-learn==1.9.0", "joblib==1.6.0", "setuptools==78.1.0"],
                   check=True)
    return python


def main():
    source = _input_root()
    manifest = json.loads((source / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("format") != "chi-adaptive-kaggle-inputs-v2":
        raise ValueError("Unsupported input manifest")
    if manifest["repo_root"] != REPO_NAME:
        raise ValueError("Repo root differs from the packaged layout")
    if manifest.get("contains_wave1_test_labels") is not False:
        raise ValueError("Input manifest does not certify blind test labels are absent")

    with tempfile.TemporaryDirectory(prefix="chi-adaptive-") as directory:
        temp = Path(directory)
        repo = temp / "repo"
        _materialize_repo(source, repo, manifest)
        for relative, expected in manifest["repo_files_sha256"].items():
            path = repo / relative
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Packaged file hash mismatch: {relative}")
        protocol = repo / "results/ppo-adaptive/chi-verify-20261222/official-protocol.json"
        if digest(protocol) != manifest["official_protocol_sha256"]:
            raise ValueError("Official protocol SHA-256 mismatch")
        python = _install_python(temp)
        env = dict(os.environ)
        env.update({
            "PYTHONPATH": str(repo),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "CHI_ADAPTIVE_OUT": "/kaggle/working/chi-adaptive-official",
            "PYTHONUTF8": "1",
        })
        versions = subprocess.check_output(
            [python, "-c", "import importlib.metadata as m,json;print(json.dumps({p:m.version(p) for p in "
             "['torch','gymnasium','mo-gymnasium','numpy','nes-py','opencv-python-headless',"
             "'scikit-learn','joblib','omegaconf']}))"],
            cwd=repo, env=env, text=True)
        print("KAGGLE ENV", versions, "CPU", os.cpu_count(), flush=True)
        result = json.loads(versions)
        expected_versions = manifest["packages"]
        if result != expected_versions:
            raise ValueError(f"Environment package lock mismatch: {result} != {expected_versions}")
        subprocess.run([python, "-u", "-m", "scripts.kaggle_chi_adaptive_runner"],
                       cwd=repo, env=env, check=True)
        output = Path("/kaggle/working/chi-adaptive-official/official-results.json")
        if not output.is_file():
            raise RuntimeError("Kaggle runner did not produce official-results.json")
        final = json.loads(output.read_text(encoding="utf-8"))
        if not final.get("all_runs_complete") or final.get("test_labels_used") is not False:
            raise RuntimeError("Kaggle runner output failed final protocol checks")
        print("KAGGLE ADAPTIVE PPO COMPLETE", json.dumps({
            "runs": len(final["train_runs"]),
            "train_steps": final["training_steps_total"],
            "eval_cells": len(final["evaluation_cells"]),
            "test_labels_used": final["test_labels_used"],
        }), flush=True)


if __name__ == "__main__":
    main()
