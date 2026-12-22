"""Build private CPU-only Kaggle jobs from a strict file list, no credentials."""

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path("tmp/pdfs/wave2")
DATA = "hiennguyen396/ppo-hien-wave2-input-70ae865"
INPUTS = {
    "encoder": "8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191",
    "source": "d309de4e96abd1571d1db516cff1a1b58c1a04476bf9abc8d343078a70ca4ab1",
    "A11": "ce35b54e920a80daf8d034ce0c7c9d3716cccd6676f2b0676d05e9a75f35ef53",
    "A33": "4780d81a18ff4638db0337d4f80be1cb5bd1e5400b48dfc90fb7335eb2788d89",
}
BOOT = """
import base64,hashlib,json,os,subprocess,sys,tempfile,zlib,shutil
from pathlib import Path
payload=json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
with tempfile.TemporaryDirectory() as t:
    work=Path(t)
    for name,value in payload["code"].items():
        target=work/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(base64.b64decode(value))
    (work/"inputs").mkdir()
    for key,digest in payload["inputs"].items():
        src,=Path("/kaggle/input").rglob(key+".pt")
        if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
            raise ValueError(key)
        (work/"inputs"/(key+".pt")).symlink_to(src)
    print("Verified inputs",flush=True)
    def run(*argv):
        subprocess.run(argv,cwd=t,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONPATH=t,PYTHONWARNINGS="ignore"))
    run(sys.executable,"-m","pip","install","-q","uv")
    uv=shutil.which("uv")
    run(uv,"venv","--python","3.12","venv")
    py=str(work/"venv/bin/python")
    run(uv,"pip","install","--python",py,"torch==2.15.0+cpu","--index","https://download.pytorch.org/whl/cpu")
    run(uv,"pip","install","--python",py,"numpy==1.26.4","gymnasium==1.4.0","mo-gymnasium==1.3.2","gym-super-mario-bros==7.4.0","nes-py==8.2.1","opencv-python-headless==4.11.0.86","omegaconf==2.4.0","setuptools==78.1.0")
    run(py,"-u","-m",*payload["args"],"--out","/kaggle/working/wave2")
"""


def build(job):
    files = {str(f): f for f in Path("mario_ppo").glob("*.py")}
    if job in ("A11", "A33"):
        for name in ("experiment_protocol", "train_test_sampling", "seven_action_branches"):
            f = Path(f"scripts/ppo_validation/{name}.py")
            files[str(f)] = f
        module = "hien_wave2_collect"
        inputs = ["encoder", job]
    elif job == "paired":
        module = "hien_paired_validation"
        inputs = []
    else:
        if job not in ("711", "712", "713"):
            raise ValueError(job)
        module = "hien_beta_pilot"
        inputs = ["encoder", "source"]
        files["predictor.npz"] = ROOT / "predictor.npz"
    files[f"scripts/{module}.py"] = Path(f"scripts/{module}.py")
    data = {
        "code": {k: base64.b64encode(v.read_bytes()).decode() for k, v in files.items()},
        "inputs": {k: INPUTS[k] for k in inputs},
        "args": ["scripts." + module] + ([] if job == "paired" else [job]),
    }
    data["code"]["scripts/__init__.py"] = ""
    script = BOOT.replace(
        "PAYLOAD", repr(base64.b64encode(zlib.compress(json.dumps(data).encode())).decode())
    )
    compile(script, "run.py", "exec")
    slug = "hien-wave2-" + job.lower() + "-70ae865"
    meta = {
        "id": "hiennguyen396/" + slug,
        "title": "Hien Wave2 " + job + " 70ae865",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [] if job == "paired" else [DATA],
    }
    if job == "paired":
        meta["kernel_sources"] = [f"hiennguyen396/hien-wave2-{s}-70ae865" for s in (711, 712, 713)]
    out = ROOT / job
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_bytes(script.encode())
    (out / "kernel-metadata.json").write_text(json.dumps(meta))
    if {p.name for p in out.iterdir()} != {"kernel-metadata.json", "run.py"}:
        raise ValueError("Unexpected extra files")
    print(meta["id"], len(script), hashlib.sha256(script.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+")
    for job in parser.parse_args().jobs:
        build(job)
