"""Chạy một cấu hình PPO 1M trong kernel Kaggle CPU riêng tư."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_python(tmp):
    # Tách môi trường NumPy 1.x khỏi Python hệ thống của Kaggle.
    uv = shutil.which("uv")
    if not uv:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(tmp / "tool"),
                        "uv"], check=True)
        uv = str(tmp / "tool/bin/uv")
    venv = tmp / "python"
    subprocess.run([uv, "venv", "--python", "3.12", str(venv)], check=True)
    python = str(venv / "bin/python")
    subprocess.run([uv, "pip", "install", "--python", python, "torch==2.15.0+cpu",
                    "--index", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([uv, "pip", "install", "--python", python, "numpy==1.26.4",
                    "gymnasium==1.4.0", "mo-gymnasium==1.3.2", "gym-super-mario-bros==7.4.0",
                    "nes-py==8.2.1", "opencv-python-headless==4.11.0.86", "omegaconf==2.4.0",
                    "setuptools==78.1.0"], check=True)
    return python


def restore(bundle, root, input_root):
    code = root / "frozen"
    for relative, source in bundle["files"].items():
        target = root / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(source.encode("utf-8"))
        if sha(target) != bundle["hashes"][relative]:
            raise ValueError(f"Sai mã băm {relative}")
    if "start.pt" in bundle["hashes"]:
        candidates = [p for p in input_root.rglob("start.pt") if sha(p) == bundle["hashes"]["start.pt"]]
        if len(candidates) != 1:
            raise ValueError("Cần đúng một bản start.pt đã xác minh")
        shutil.copyfile(candidates[0], root / "start.pt")
    return code


def train(bundle, root, output, python):
    name = bundle["name"]
    code = root / "frozen"
    env = dict(os.environ, PYTHONPATH=str(code), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    config = f"../configs/{name}.yaml"
    run = root / name
    started = time.monotonic()
    print("TRAIN", name, "CPU", os.cpu_count(), "host", platform.machine(), flush=True)
    versions = subprocess.check_output([python, "-c",
        "import json, importlib.metadata as m; print(json.dumps({p:m.version(p) for p in "
        "['torch','gymnasium','mo-gymnasium','numpy','nes-py','opencv-python-headless']}))"],
        cwd=code, env=env, text=True)
    print(versions, flush=True)
    for package, expected in bundle["packages"].items():
        if json.loads(versions)[package] != expected:
            raise ValueError(package)
    subprocess.run([python, "-u", "-m", "mario_ppo.train", "--config", config],
                   cwd=code, env=env, check=True)
    subprocess.run([python, "-c", "from scripts.ppo_suite import validate_train, OmegaConf, Path; "
                    f"validate_train(Path('../{name}'), OmegaConf.load('{config}'))"],
                   cwd=code, env=env, check=True)
    output.mkdir(exist_ok=True, parents=True)
    destination = output / name
    shutil.copytree(run, destination)
    checkpoint = destination / "checkpoints/step_001003520.pt"
    metadata = dict(name=name, versions=json.loads(versions), seconds=round(time.monotonic()-started, 2),
                    cpu_count=os.cpu_count(), hashes=bundle["hashes"], sha256=sha(checkpoint))
    (destination / "kaggle-run.json").write_text(json.dumps(metadata, indent=2))
    print("TRAIN COMPLETE", name, metadata["sha256"], flush=True)


def main(bundle):
    with tempfile.TemporaryDirectory(prefix="mario-ppo-") as directory:
        root = Path(directory)
        restore(bundle, root, Path("/kaggle/input"))
        python = setup_python(root)
        train(bundle, root, Path("/kaggle/working"), python)
