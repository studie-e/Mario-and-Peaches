"""One-shot collection of only Wave 2 outputs. No Wave 1 test access."""

import argparse
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from kaggle import api


def fetch(job, dest):
    ref = "hiennguyen396/hien-wave2-" + job.lower() + "-70ae865"
    if (dest / job).is_dir():
        return "COMPLETE"
    state = api.kernels_status(ref).status.name
    if state != "COMPLETE":
        return state
    with TemporaryDirectory(dir=dest) as td:
        api.kernels_output(ref, path=td, file_pattern=r".*\.(json|csv|npz)$", quiet=True)
        folder = Path(td) / "wave2" / job
        if not folder.exists():
            raise FileNotFoundError(f"Missing output {ref}")
        files = list(folder.rglob("*"))
        if any(f.is_symlink() or (f.is_file() and f.suffix not in (".json", ".csv", ".npz")) for f in files):
            raise ValueError("Unexpected output")
        for key in (
            ["plan.json", "branches.csv", "features.npz", "states.csv"]
            if job.startswith("A")
            else [
                "summary.json",
                *(
                    f"{arm}/{file}.json"
                    for arm in ("fixed", "adaptive", "shuffled")
                    for file in ("updates", "validation")
                ),
            ]
        ):
            if not (folder / key).is_file():
                raise ValueError(f"Missing {ref}/{key}")
        folder.rename(dest / job)
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--python", required=True, help="Python with PPO dependencies")
    p.add_argument("--wait", type=int, default=0, help="Maximum minutes to wait")
    args = p.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    stop = time.monotonic() + args.wait * 60
    last = None
    while True:
        states = {}
        for job in ("711", "712", "713", "A11", "A33"):
            try:
                states[job] = fetch(job, args.out)
            except (OSError, ValueError, TimeoutError, RuntimeError) as err:
                states[job] = type(err).__name__
        complete = {j for j, s in states.items() if s == "COMPLETE"}
        print(time.strftime("%H:%M:%S"), states, flush=True)
        if complete and complete != last:
            subprocess.run([args.python, "-m", "scripts.hien_wave2_results", str(args.out)], check=True)
            last = complete
        if len(complete) == len(states) or time.monotonic() >= stop:
            break
        time.sleep(min(180, max(0.0, stop - time.monotonic())))


if __name__ == "__main__":
    main()
