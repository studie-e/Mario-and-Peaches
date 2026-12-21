"""Build a private CPU kernel for the four matched reward-39 replays."""
import hashlib
import json
from pathlib import Path

from scripts.prepare_kaggle_ppo import DATASET, USER, ROOT

OUT = Path("tmp/pdfs/kaggle-reward39-20261222")
JOB = "4-2-B-s11"
RUN = """
def main(bundle):
    dest = Path("/kaggle/working/reward39")
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reward39-") as tmp:
        work = Path(tmp)
        history = work / "results/ppo-team-20261220"
        code = restore(bundle, history, Path("/kaggle/input"))
        python = setup_python(work)
        env = dict(os.environ, PYTHONPATH=str(code), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        installed = json.loads(subprocess.check_output(
            [python, "-c", "import importlib.metadata as m,json;print(json.dumps({p:m.version(p) for p in "
             + repr(list(bundle["packages"])) + "}))"], env=env, cwd=work, text=True))
        if installed != bundle["packages"]:
            raise ValueError(installed)
        print("Reward39", installed, "CPUs", os.cpu_count(), flush=True)
        started = time.monotonic()
        try:
            subprocess.run([python, "-u", "-m", "scripts.reward_fork_42", "--root", str(dest)],
                           check=True, cwd=work, env=env)
        finally:
            info = dict(seconds=time.monotonic()-started, versions=installed,
                        cpus=os.cpu_count(), hashes=bundle["hashes"])
            (dest / "kaggle-run.json").write_text(json.dumps(info, indent=2))
        print((dest / "comparison.json").read_text(), flush=True)
"""


def build():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    checksums = protocol["sha256"]
    sources = {}
    for name in checksums:
        if (name.startswith("frozen/mario_ppo/") and name.endswith(".py")
                or name == "frozen/scripts/ppo_suite.py"):
            content = (ROOT / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != checksums[name]:
                raise ValueError(name)
            sources[name] = content.decode("utf-8")
    sources["frozen/scripts/__init__.py"] = ""
    sources["frozen/scripts/reward_fork_42.py"] = Path("scripts/reward_fork_42.py").read_text(encoding="utf-8")
    sources["protocol.json"] = json.dumps({"sha256": {"start.pt": checksums["start.pt"]}})
    for name in ("config.yaml", "progress.csv", "reward_stats.csv"):
        rel = f"{JOB}/{name}"
        sources[rel] = (ROOT / rel).read_text(encoding="utf-8")
    hashes = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()}
    hashes["start.pt"] = checksums["start.pt"]
    bundle = dict(files=sources, hashes=hashes, packages=protocol["packages"])
    base = Path("scripts/kaggle_ppo_worker.py").read_text(encoding="utf-8").split("def train(")[0]
    script = base + RUN + "\nif __name__ == '__main__':\n    main(" + repr(bundle) + ")\n"
    compile(script, "reward39.py", "exec")
    if any(x in script for x in ("KGAT_", "credentials.json", "KAGGLE_API_TOKEN")):
        raise ValueError("Unexpected authentication material")
    meta = dict(id=f"{USER}/ppo-team10-reward39-20261222", title="PPO Team10 Reward39 20261222",
                code_file="reward39.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_internet=True, dataset_sources=[DATASET])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "reward39.py").write_bytes(script.encode())
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    if {p.name for p in OUT.iterdir()} != {"reward39.py", "kernel-metadata.json"}:
        raise ValueError("Unexpected file in kernel folder")
    print(meta["id"], OUT, len(script.encode()))
    return bundle


if __name__ == "__main__":
    build()
