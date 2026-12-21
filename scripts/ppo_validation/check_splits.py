"""Ghép dữ liệu nhiều người, kiểm rò rỉ giữa các tập và đếm nhãn từng tập. Chỉ cần NumPy.

    python -m scripts.ppo_validation.check_splits --data <pilot của Hiền> <thư mục train> <thư mục validation> --out <thư mục>

Mặc định bỏ qua nhãn test. Thêm --open-test đúng một lần, sau khi Linh đã giao dự đoán đóng băng.
Ghi `metrics.csv` (nhãn từng trạng thái), `split_summary.csv` và `excluded.csv`.
"""
import argparse
import json
from pathlib import Path

from scripts.ppo_validation.decision_metrics import read, state_metrics, validate, write
from scripts.ppo_validation.experiment_protocol import ROOT, load
from scripts.ppo_validation.train_test_sampling import load_supplement

PRIORITY = ["test", "external", "validation", "train"]


def assign(state, supplement):
    """Tập của một trạng thái. Nhãn split của pilot được đổi theo bản bổ sung."""
    split = state["split"]
    if split in ("illustration", "demo"):
        return None
    if split in ("pilot", "holdout"):
        pilot = supplement["pilot"]
        if state["checkpoint"] in pilot["external_checkpoints"]:
            return "external"
        if state["checkpoint"] in pilot["train_checkpoints"]:
            return "train"
    if split in ("train", "validation", "test"):
        return split
    raise ValueError(f"{state['state_id']}: không rõ tập {split}")


def merge(folders, supplement):
    states, branches, excluded = {}, [], []
    for folder in folders:
        for s in read(Path(folder) / "states.csv"):
            if s.get("status", "ok") == "not_reached":
                excluded.append(dict(state_id=s["state_id"], split=s["split"], reason="lượt không tới vị trí đã rút"))
                continue
            split = assign(s, supplement)
            if split is None:
                excluded.append(dict(state_id=s["state_id"], split=s["split"], reason="ca minh họa"))
                continue
            if s["state_id"] in states:
                raise ValueError(f"Trùng state_id {s['state_id']} giữa hai thư mục")
            # Hiền ghi episode = 1 cho mọi lượt mới, nên tự ghép khóa lượt gốc.
            states[s["state_id"]] = dict(s, split=split, episode=f"{s['checkpoint']}-{s['prefix_seed']}")
        branches += read(Path(folder) / "branches.csv")
    return states, branches, excluded


def remove_leaks(states):
    episodes = {}
    for s in states.values():
        if episodes.setdefault(s["episode"], s["split"]) != s["split"]:
            raise ValueError(f"Lượt {s['episode']} nằm ở hai tập")
    kept, owner, excluded = {}, {}, []
    for key, s in sorted(states.items(), key=lambda item: (PRIORITY.index(item[1]["split"]), item[0])):
        first = owner.setdefault(s["obs_hash"], s["split"])
        if first == s["split"]:
            kept[key] = s
        else:
            excluded.append(dict(state_id=key, split=s["split"], reason=f"cùng ảnh với tập {first}"))
    return kept, excluded


def summarise(rows, supplement, threshold):
    out = []
    for split in ("train", "validation", "test", "external"):
        mine = [r for r in rows if r["split"] == split]
        if not mine:
            continue
        positive = sum(r["D_cv"] >= threshold for r in mine)
        need = supplement["minimum_per_class"].get(split, 1)
        episodes = len({r["episode"] for r in mine})
        enough = min(positive, len(mine) - positive) >= need
        if split == "test":
            enough &= episodes >= supplement["minimum_test_episodes"]
        out.append(dict(split=split, episodes=episodes, states=len(mine), important=positive, other=len(mine) - positive,
                        important_by_plain_D=sum(r["D"] >= threshold for r in mine), min_sets=min(r["sets"] for r in mine),
                        needed_per_class=need, enough=int(enough)))
    return out


def run(folders, out, root=ROOT, open_test=False):
    plan, supplement = load(root), load_supplement(root)
    threshold = float(plan["metrics"]["important_state"].split(">=")[1])
    states, branches, excluded = merge(folders, supplement)
    states, leaks = remove_leaks(states)
    out.mkdir(parents=True, exist_ok=True)
    if open_test and (out / "test_opened.json").exists():
        raise FileExistsError("Nhãn test đã mở một lần")
    if not open_test:
        # Trạng thái test vẫn được dùng để phát hiện ảnh trùng ở trên. Chỉ nhãn bị giữ lại.
        states = {k: s for k, s in states.items() if s["split"] != "test"}
    clean, rejected = validate([b for b in branches if b["state_id"] in states], states.values())
    rows = [state_metrics(s, clean[k]) for k, s in sorted(states.items()) if clean.get(k)]
    excluded += leaks + [dict(state_id=k, split=s["split"], reason="chưa có bộ đủ bảy hành động")
                         for k, s in states.items() if not clean.get(k)]
    summary = summarise(rows, supplement, threshold)
    write(out / "metrics.csv", rows)
    write(out / "split_summary.csv", summary)
    write(out / "excluded.csv", excluded)
    write(out / "rejected.csv", rejected)
    if open_test:
        (out / "test_opened.json").write_text(json.dumps(dict(states=sum(r["split"] == "test" for r in rows))) + "\n")
    return rows, summary, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--open-test", action="store_true")
    args = parser.parse_args()
    _, summary, excluded = run(args.data, args.out, args.root, args.open_test)
    for s in summary:
        print(f"{s['split']}: {s['states']} trạng thái, {s['episodes']} lượt | quan trọng {s['important']}, còn lại {s['other']} "
              f"| {'đủ hai lớp' if s['enough'] else 'CHƯA ĐỦ, cần ' + str(s['needed_per_class']) + ' mỗi lớp'}")
    print(f"Loại {len(excluded)} trạng thái, xem excluded.csv")


if __name__ == "__main__":
    main()
