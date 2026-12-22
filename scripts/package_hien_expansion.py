"""Prepare the two private training kernels without submitting them."""
import base64
import hashlib
import json
import zlib
from pathlib import Path

from scripts.hien_wave2_package import BOOT, DATA, INPUTS


def package(name, root):
    files = [*Path("mario_ppo").glob("*.py"), Path("scripts/hien_expand_data.py"),
             Path("scripts/hien_wave2_package.py")]
    for module in ("decision_metrics", "experiment_protocol", "train_test_sampling", "seven_action_branches"):
        files.append(Path(f"scripts/ppo_validation/{module}.py"))
    code = {p.as_posix(): base64.b64encode(p.read_bytes()).decode() for p in files}
    code["scripts/__init__.py"] = ""
    payload = {"code": code, "inputs": {k: INPUTS[k] for k in ("encoder", name)},
               "args": ["scripts.hien_expand_data", name, "--collect"]}
    encoded = base64.b64encode(zlib.compress(json.dumps(payload).encode())).decode()
    script = BOOT.replace("PAYLOAD", repr(encoded))
    compile(script, "run.py", "exec")
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "run.py").write_bytes(script.encode())
    metadata = {"id": f"hiennguyen396/hien-expanded-train-{name.lower()}-20261222",
                "title": f"Hien expanded train {name} 20261222", "code_file": "run.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": False, "enable_internet": True, "dataset_sources": [DATA]}
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(name, hashlib.sha256(script.encode()).hexdigest())


if __name__ == "__main__":
    for checkpoint in ("A11", "A33"):
        package(checkpoint, Path("tmp/pdfs/expanded-train-kaggle"))
