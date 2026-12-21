"""Build a private CPU kernel for the four matched reward-39 replays."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.prepare_kaggle_ppo import DATASET, USER, ROOT

OUT = Path("tmp/pdfs/kaggle-reward39-20261222")
RUN = """
def select_profile(python, work, env, dest, reference):
    # Each library reads its dispatch settings on import. Always use a new process.
    profiles = [{}, {"MKL_CBWR":"AVX2"}, {"MKL_ENABLE_INSTRUCTIONS":"AVX2"},
                {"MKL_CBWR":"COMPATIBLE"}, {"MKL_CBWR":"SSE4_2"}, {"MKL_CBWR":"AVX"}]
    trials = []
    for profile in profiles:
        actual = json.loads(subprocess.check_output(
            [python, "-m", "scripts.reward_cpu_probe"], cwd=work, env=dict(env, **profile), text=True))
        diff = [k for k in reference if actual.get(k) != reference[k]]
        trials.append(dict(profile=profile, mismatched=diff, actual=actual))
        print("CPU calibration", profile, "differences", diff, flush=True)
        if not diff:
            break
    best = min(trials, key=lambda t: len(t["mismatched"]))
    report = dict(reference=reference, trials=trials, chosen=best["profile"],
                  cpu=next((x for x in Path("/proc/cpuinfo").read_text().splitlines()
                            if x.startswith("model name")), "unknown"))
    (dest/"calibration.json").write_text(json.dumps(report, indent=2))
    # The probe only selects the math backend. The historical checks still decide acceptance.
    return dict(env, **best["profile"])


def main(bundle):
    dest = Path("/kaggle/working") / ("reward" + str(bundle["target"]))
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
        print("Reward replay", bundle["seed"], bundle["target"], installed, "CPUs", os.cpu_count(), flush=True)
        if bundle["seed"] == 11:
            env = select_profile(python, work, env, dest, bundle["reference"])
        started = time.monotonic()
        try:
            subprocess.run([python, "-u", "-m", "scripts.reward_fork_42", "--seed", str(bundle["seed"]), "--root", str(dest)],
                           check=True, cwd=work, env=env)
        finally:
            info = dict(seconds=time.monotonic()-started, versions=installed,
                        cpus=os.cpu_count(), hashes=bundle["hashes"])
            (dest / "kaggle-run.json").write_text(json.dumps(info, indent=2))
        print((dest / "comparison.json").read_text(), flush=True)
"""


def build(seed=11):
    target = {11:39,22:61}[seed]
    job = f"4-2-B-s{seed}"
    out = OUT.with_name(f"kaggle-reward{target}-20261222")
    with (ROOT/f"4-2-C-s{seed}"/"reward_stats.csv").open() as f:
        capped = list(csv.DictReader(f))
    with (ROOT/job/"reward_stats.csv").open() as f:
        baseline = list(csv.DictReader(f))
    idx = target-1
    if (baseline[:idx] != capped[:idx] or int(capped[idx]["global_step"]) != target*4096
            or abs(float(capped[idx]["withheld_bonus"])-3.77)>1e-6
            or abs(float(baseline[idx]["raw_sum"])-float(capped[idx]["raw_sum"])-3.77)>1e-5):
        raise ValueError("Unmatched historical intervention")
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
    sources["frozen/scripts/reward_cpu_probe.py"] = Path("scripts/reward_cpu_probe.py").read_text(encoding="utf-8")
    ref = None
    if seed == 11:
        local = Path("results/ppo-adaptive/reward39/B/updates.json")
        prefix = json.loads(local.read_text())[:7]
        if [r["rollout"] for r in prefix] != list(range(1, 8)):
            raise ValueError("Need the seven verified seed-11 reference updates")
        sources[f"{job}/reference_updates.json"] = json.dumps(prefix)
        ref = json.loads(subprocess.check_output(
            [sys.executable, "-m", "scripts.reward_cpu_probe"], text=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")))
    sources["protocol.json"] = json.dumps({"sha256": {"start.pt": checksums["start.pt"]}})
    for name in ("config.yaml", "progress.csv", "reward_stats.csv"):
        rel = f"{job}/{name}"
        sources[rel] = (ROOT / rel).read_text(encoding="utf-8")
    hashes = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()}
    hashes["start.pt"] = checksums["start.pt"]
    bundle = dict(files=sources, hashes=hashes, packages=protocol["packages"], reference=ref, seed=seed, target=target)
    base = Path("scripts/kaggle_ppo_worker.py").read_text(encoding="utf-8").split("def train(")[0]
    script = base + RUN + "\nif __name__ == '__main__':\n    main(" + repr(bundle) + ")\n"
    compile(script, "reward39.py", "exec")
    if any(x in script for x in ("KGAT_", "credentials.json", "KAGGLE_API_TOKEN")):
        raise ValueError("Unexpected authentication material")
    meta = dict(id=f"{USER}/ppo-team10-reward{target}-20261222", title=f"PPO Team10 Reward{target} 20261222",
                code_file="reward39.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_internet=True, dataset_sources=[DATASET])
    meta["code_file"] = f"reward{target}.py"
    out.mkdir(exist_ok=True, parents=True)
    (out / meta["code_file"]).write_bytes(script.encode())
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    if {p.name for p in out.iterdir()} != {meta["code_file"], "kernel-metadata.json"}:
        raise ValueError("Unexpected file in kernel folder")
    print(meta["id"], out, len(script.encode()))
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(11,22), default=11)
    build(parser.parse_args().seed)
