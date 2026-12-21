"""Đóng gói cục bộ worker Kaggle từ mã đã khóa. Không gửi dữ liệu."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("results/ppo-team-20261220")
OUT = Path("tmp/pdfs/kaggle-20261220")
USER = "hiennguyen396"
DATASET = f"{USER}/ppo-team10-transfer-20261220"


def build(name, root=ROOT):
    plan = json.loads((root / "protocol.json").read_text())
    if name not in plan["jobs"] or (root / name).exists():
        raise ValueError(f"Không thuộc hàng chờ hoặc đã chạy trên máy: {name}")
    config = f"configs/{name}.yaml"
    paths = [p for p in plan["sha256"] if p.startswith("frozen/mario_ppo/") and p.endswith(".py")]
    paths += [config, "frozen/scripts/ppo_suite.py"]
    files = {}
    for path in paths:
        data = (root / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != plan["sha256"][path]:
            raise ValueError(path)
        files[path] = data.decode("utf-8")
    transfer = name.startswith("4-2-")
    if transfer:
        paths.append("start.pt")
    bundle = dict(name=name, files=files, hashes={p: plan["sha256"][p] for p in paths},
                  packages=plan["packages"])
    title = "PPO Team10 " + name.replace("-", " ") + " 20261220"
    slug = title.lower().replace(" ", "-")
    metadata = dict(id=f"{USER}/{slug}", title=title, code_file="train.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=True,
                    dataset_sources=[DATASET] if transfer else [])
    return bundle, metadata


def prepare(name):
    bundle, meta = build(name)
    folder = OUT / "kernels" / name
    folder.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("kaggle_ppo_worker.py").read_text(encoding="utf-8")
    script = worker + "\n\nif __name__ == '__main__':\n    main(" + repr(bundle) + ")\n"
    compile(script, str(folder / meta["code_file"]), "exec")
    (folder / meta["code_file"]).write_bytes(script.encode("utf-8"))
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, meta["id"], len(script.encode("utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+")
    for name in parser.parse_args().jobs:
        prepare(name)
