"""Phối hợp 3 kernel Kaggle CPU với hàng đợi PPO WSL đã chạy từ trước."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.prepare_kaggle_ppo import OUT, ROOT, USER, DATASET
from scripts.ppo_suite import digest, save


INITIAL = ("4-2-C-s33", "4-2-B-s22", "1-1-g99-n99-s22")
# Các gói chưa được Kaggle xác nhận vào lúc khởi tạo lần đầu (HTTP 429).
WAITING = ("1-1-g99-n99-s11", "1-1-g90-n90-s22", "1-1-g90-n99-s22", "1-1-g99-n90-s22")
TRACKER = ROOT / "kaggle.json"


def checked_folder(name):
    folder = OUT / "kernels" / name
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    expected = f"{USER}/ppo-team10-{name.lower()}-20261220"
    if (meta["id"] != expected or meta["is_private"] is not True or meta["enable_gpu"] is not False
            or meta["code_file"] != "train.py" or meta["kernel_type"] != "script"
            or meta["dataset_sources"] != ([DATASET] if name.startswith("4-2-") else [])
            or sorted(p.name for p in folder.iterdir()) != ["kernel-metadata.json", "train.py"]):
        raise ValueError(f"Kiểm tra lại thư mục {name}")
    return folder, expected


def initialize():
    jobs = json.loads((ROOT / "protocol.json").read_text())["jobs"]
    state = {}
    for name in jobs[1:]:
        folder, ref = checked_folder(name)
        stage = "submitted" if name in INITIAL else "waiting" if name in WAITING else "saved"
        state[name] = dict(ref=ref, sha256=digest(folder / "train.py"), stage=stage)
    return state


class Busy(RuntimeError):
    """Kaggle từ chối trước khi tạo phiên. Có thể thử lại sau."""


def call(*args, timeout=120):
    env = os.environ.copy()
    if env.get("KAGGLE_CONFIG_DIR"):
        env["HOME"] = str(Path(env["KAGGLE_CONFIG_DIR"]).parent)
    proc = subprocess.run(["kaggle", "kernels", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout, env=env)
    if any(key in proc.stdout.lower() for key in ("too many requests", "maximum batch cpu session",
                                                 "rate limited", "429 client error")):
        raise Busy("Đã chạm hạn mức Kaggle, chờ trước khi thử lại")
    if proc.returncode:
        raise RuntimeError(f"Kaggle {args[0]} thất bại, mã {proc.returncode}")
    return proc.stdout


def persist(state):
    save(TRACKER, dict(checked=datetime.now().astimezone().isoformat(timespec="seconds"), jobs=state))


def poll(name, job):
    ref = job["ref"]
    if job["stage"] != "downloading":
        reply = call("status", ref)
        match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", reply)
        if not match:
            raise RuntimeError("Không nhận diện được trạng thái Kaggle")
        status = job["remote"] = match[1]
        print(name, status, flush=True)
        if status in ("ERROR", "CANCELLED", "CANCELED", "FAILED"):
            job["stage"] = "failed"
            return
        if status != "COMPLETE":
            return
        job["stage"] = "downloading"
    target = OUT / "downloaded" / name
    target.mkdir(exist_ok=True, parents=True)
    call("output", ref, "-p", str(target), "-q", "--page-size", "100", timeout=900)
    matches = list(target.rglob("kaggle-run.json"))
    if len(matches) != 1 or json.loads(matches[0].read_text())["name"] != name:
        raise ValueError("Thiếu manifest đầu ra")
    if (ROOT / name).exists():
        job["stage"] = "kept_separate"
        return
    subprocess.run([sys.executable, "-m", "scripts.import_kaggle_ppo", str(matches[0].parent)], check=True)
    job["stage"] = "imported"


def remaining(state):
    return [n for n, job in state.items() if job["stage"] in ("submitted", "submitting", "downloading")]


def next_job(state, order, current):
    # WSL lấy từ đầu, Kaggle lấy từ cuối. Không tính model đã nhập vào khoảng cách hai hàng.
    candidates = [name for name in order[order.index(current) + 1:]
                  if name in state and state[name]["stage"] in ("saved", "waiting") and not (ROOT / name).exists()]
    return candidates[-1] if len(candidates) > 1 else None


def checked_submission(name, job):
    folder, ref = checked_folder(name)
    if job["ref"] != ref or digest(folder / "train.py") != job["sha256"]:
        raise ValueError(f"Thay đổi sau khi đóng gói: {name}")
    return folder, ref


def tick(state, save_pending=True):
    plan = json.loads((ROOT / "protocol.json").read_text())["jobs"]
    for name in remaining(state):
        job = state[name]
        try:
            poll(name, job)
            job.pop("warning", None)
        except (ValueError, subprocess.CalledProcessError) as error:
            job["stage"] = "check_failed"
            job["warning"] = str(error)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            job["warning"] = str(error)
        persist(state)
    local = json.loads((ROOT / "status.json").read_text())
    if local["stage"] in ("complete", "error") or any(j["stage"] in ("failed", "check_failed")
                                                      for j in state.values()):
        return bool(remaining(state))
    for name in state:
        if state[name]["stage"] in ("saved", "waiting") and (ROOT / name).exists():
            state[name]["stage"] = "local"
    if any("warning" in state[n] for n in remaining(state)):
        return True
    if save_pending and len(remaining(state)) == 3:
        for name, job in state.items():
            if job["stage"] != "waiting":
                continue
            folder, ref = checked_submission(name, job)
            try:
                reply = call("push", "--no-run", "-p", str(folder))
                if "successfully saved without running" not in reply or ref not in reply:
                    raise RuntimeError("Cần kiểm tra phản hồi khi lưu kernel")
                job["stage"] = "saved"
                job.pop("warning", None)
            except Busy as error:
                job["warning"] = str(error)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                job["stage"] = "check_failed"
                job["warning"] = str(error)
            break
    while len(remaining(state)) < 3:
        name = next_job(state, plan, local["job"])
        if name is None:
            for n, candidate in state.items():
                if candidate["stage"] in ("saved", "waiting"):
                    candidate["stage"] = "reserved_local"
            break
        job = state[name]
        folder, ref = checked_submission(name, job)
        previous = job["stage"]
        job["stage"] = "submitting"
        persist(state)
        try:
            reply = call("push", "-p", str(folder))
            if "successfully pushed" not in reply or ref not in reply:
                raise RuntimeError("Kaggle chưa xác nhận lần gửi")
            job["stage"] = "submitted"
            job.pop("warning", None)
        except Busy as error:
            job["stage"] = previous
            job["warning"] = str(error)
            persist(state)
            return True
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            # Nếu kết quả gửi chưa rõ thì chỉ hỏi trạng thái, không gửi lần hai.
            job["warning"] = str(error)
            break
        persist(state)
        # Chỉ gửi một phiên mới trong mỗi chu kỳ.
        break
    persist(state)
    return bool(remaining(state))


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Theo dõi, nhập và gửi tiếp tối đa 3 job đồng thời")
    args = parser.parse_args()
    with (OUT / "kaggle.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(TRACKER.read_text())["jobs"] if TRACKER.is_file() else initialize()
        if not args.run:
            print("Đang theo dõi", remaining(state))
            return
        first = True
        while tick(state, save_pending=not first):
            first = False
            time.sleep(300)


if __name__ == "__main__":
    main()
