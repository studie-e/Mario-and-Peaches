"""Xem tiến độ trong Ubuntu, không nạp Torch. Thêm --watch để tự cập nhật."""
import argparse
from collections import Counter, deque
import csv
from datetime import datetime
import json
from pathlib import Path
import time


def show(root):
    plan = json.loads((root / "protocol.json").read_text())
    state = json.loads((root / "status.json").read_text())
    total = len(plan["jobs"])
    finished = [root / name for name in plan["jobs"] if (root / name / "trained.json").exists()]
    graded = sum((run / f"eval-{s}.json").exists() for run in finished for s in plan["eval_seeds"])
    print(datetime.now().strftime("%d/%m %H:%M:%S"), "·", state["stage"], state.get("job", ""),
          f"· đã train {len(finished)}/{total} · đã chấm {graded * plan['episodes']}/{total*len(plan['eval_seeds'])*plan['episodes']}")
    if state["stage"] == "error":
        print(state["message"])
    if state["stage"] == "train":
        run = root / state["job"]
        if (run / "progress.csv").is_file():
            with (run / "progress.csv").open() as f:
                last = deque(csv.DictReader(f), maxlen=1)
            if last and last[0].get("flag_rate"):
                r = last[0]
                print(f"Bước {int(r['global_step']):,} / 1,003,520 · SPS {r['sps']} · "
                      f"x trung bình {r['x_pos']} · cờ train {r['flag_rate']}")
    elif state["stage"] == "eval":
        print("Seed chấm", state["seed"])
    if (root / "kaggle.json").exists():
        cloud = json.loads((root / "kaggle.json").read_text())
        jobs = cloud["jobs"]
        totals = Counter(j["stage"] for j in jobs.values())
        running = [name for name, j in jobs.items()
                   if j["stage"] == "submitted" and j.get("remote") == "RUNNING"]
        print(f"Kaggle {cloud['checked']} · đang chạy {len(running)} · đã lưu {totals['saved']} · "
              f"chờ tải {totals['waiting']} · đã nhập {totals['imported']}")
        if running:
            print("Kernel", ", ".join(running))
        for name, j in jobs.items():
            if j.get("warning") or j["stage"] in ("failed", "check_failed", "kept_separate"):
                print(name, j["stage"], j.get("warning", ""))
    return state["stage"] in ("complete", "error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/ppo-team-20261220"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while not show(args.root) and args.watch:
        time.sleep(30)
