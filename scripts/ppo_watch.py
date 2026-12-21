"""Theo dõi một hàng đợi đang chạy trong WSL. Không khởi động lại train hay push Git."""
import argparse
import csv
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path("results/ppo-team-20261220")


def queue_active(root):
    import fcntl
    with (root / "queue.lock").open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def snapshot(root):
    state = json.loads((root / "status.json").read_text())
    plan = json.loads((root / "protocol.json").read_text())
    runs = [root / name for name in plan["jobs"]]
    info = dict(stage=state["stage"], job=state.get("job"), queue_active=queue_active(root),
                trained=sum((r / "trained.json").exists() for r in runs),
                graded=sum((r / f"eval-{s}.json").exists() for r in runs for s in plan["eval_seeds"])
                * plan["episodes"])
    if state["stage"] == "error":
        info["error"] = state.get("message")
    if info["job"] in plan["jobs"]:
        path = root / info["job"] / "progress.csv"
        if path.exists():
            with path.open() as f:
                last = deque((row for row in csv.DictReader(f) if row.get("flag_rate")), maxlen=1)
            if last:
                info.update(step=int(last[0]["global_step"]), sps=float(last[0]["sps"]))
    return info


def record(root, info):
    data = dict(checked=datetime.now().astimezone().isoformat(timespec="seconds"), **info)
    tmp = root / "watch.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(root / "watch.json")
    print(data, flush=True)


def verify(root, info):
    if (info["trained"], info["graded"]) != (17, 1020):
        record(root, dict(info, review="incomplete"))
        return 1
    results = {}
    for name, args in [("tests", ["pytest", "-q", "tests"]),
                       ("replay", ["scripts.ppo_review", "--root", str(root), "--replay"])]:
        record(root, dict(info, review=name, checks=results))
        with (root / f"watch-{name}.log").open("a") as log:
            print(datetime.now().isoformat(), file=log, flush=True)
            results[name] = subprocess.run([sys.executable, "-u", "-m", *args],
                                           stdout=log, stderr=subprocess.STDOUT).returncode
    passed = all(code == 0 for code in results.values())
    record(root, dict(info, review="needs_content_review" if passed else "check_failed", checks=results))
    return 0 if passed else 1


def watch(root):
    import fcntl
    with (root / "watch.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = None
        while True:
            info = snapshot(root)
            if info["stage"] == "complete":
                return verify(root, info)
            if info["stage"] == "error" or not info["queue_active"]:
                record(root, dict(info, review="queue_stopped"))
                return 1
            key = (info["stage"], info["job"], info["graded"], info.get("step"))
            if key != last:
                record(root, info)
                last = key
            time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    if parser.parse_args().once:
        print(snapshot(ROOT))
    else:
        raise SystemExit(watch(ROOT))
