"""Ghép dữ liệu nhiều người, đối chiếu bảng 100 lượt, bỏ ảnh trùng giữa các tập và đếm nhãn. Chỉ cần NumPy.

    python -m scripts.ppo_validation.check_splits --data <các thư mục train, validation, pilot> --out <thư mục>

Mặc định bỏ qua nhãn test. Thêm --open-test đúng một lần, sau khi Linh đã giao dự đoán đóng băng.
Ghi `metrics.csv` (nhãn từng trạng thái), `split_summary.csv` và `excluded.csv`.
"""
import argparse
import json
from pathlib import Path

from scripts.ppo_validation.decision_metrics import is_important, read, state_metrics, validate, write
from scripts.ppo_validation.experiment_protocol import ROOT, load
from scripts.ppo_validation.train_test_sampling import NAMES, episodes, load_supplement

ORDER = ["train", "validation", "test"]  # thứ tự thu, cũng là thứ tự ưu tiên khi trùng ảnh
SPLIT_OF = {name: split for split, name in NAMES.items()} | {split: split for split in ORDER}


def assign(state, supplement, table):
    """Tập của một trạng thái. Pilot đứng riêng. Lượt mới phải đúng dòng trong bảng của nhóm."""
    split, pilot = state["split"], supplement["pilot"]
    if split in ("illustration", "demo"):
        return None
    if split in ("pilot", "holdout"):
        if state["checkpoint"] in pilot["holdout_checkpoints"]:
            return "pilot_holdout"
        if state["checkpoint"] in pilot["seen_checkpoints"]:
            return "pilot"
    if split not in SPLIT_OF:
        raise ValueError(f"{state['state_id']}: không rõ tập {split}")
    split = SPLIT_OF[split]
    owner, row = table.get((state["checkpoint"], int(state["prefix_seed"])), (None, None))
    if owner != split:
        raise ValueError(f"{state['state_id']}: lượt không thuộc tập {split} trong bảng 100 lượt")
    if state.get("target_x") and float(state["target_x"]) not in row["marks"]:
        raise ValueError(f"{state['state_id']}: mốc x {state['target_x']} khác bảng 100 lượt")
    return split


def merge(folders, supplement):
    table = {(r["checkpoint"], r["prefix_seed"]): (split, r) for split in ORDER for r in episodes(split)}
    states, branches, excluded = {}, [], []
    why = {"not_reached": "lượt không tới mốc x", "same_step": "cùng một bước với mốc trước"}
    for folder in folders:
        for s in read(Path(folder) / "states.csv"):
            split = assign(s, supplement, table)
            reason = "ca minh họa" if split is None else why.get(s.get("status", "ok"))
            if reason:
                excluded.append(dict(state_id=s["state_id"], split=split or s["split"], reason=reason))
                continue
            if s["state_id"] in states:
                raise ValueError(f"Trùng state_id {s['state_id']} giữa hai thư mục")
            # Hiền ghi episode = 1 cho mọi lượt mới, nên tự ghép khóa lượt gốc.
            states[s["state_id"]] = dict(s, split=split, episode=f"{s['checkpoint']}-{s['prefix_seed']}")
        branches += read(Path(folder) / "branches.csv")
    for b in branches:
        s = states.get(b["state_id"])
        if s and s["split"] in ORDER:
            row = table[s["checkpoint"], int(s["prefix_seed"])][1]
            if int(b["continuation_seed"]) not in row["seeds"] + row["extra_seeds"]:
                raise ValueError(f"{b['state_id']}: seed tiếp diễn {b['continuation_seed']} ngoài bảng 100 lượt")
    return states, branches, excluded


def remove_duplicates(states):
    """Pilot không so ảnh với ba tập vì chỉ dùng để thử mã."""
    kept, owner, excluded = {}, {}, []
    rank = {split: i for i, split in enumerate(ORDER)}
    for key, s in sorted(states.items(), key=lambda item: (rank.get(item[1]["split"], 9), item[0])):
        first = owner.setdefault(s["obs_hash"], s["split"]) if s["split"] in rank else s["split"]
        if first == s["split"]:
            kept[key] = s
        else:
            excluded.append(dict(state_id=key, split=s["split"], reason=f"cùng ảnh với tập {first}"))
    return kept, excluded


def summarise(rows, supplement, threshold):
    out = []
    for split in (*ORDER, "pilot", "pilot_holdout"):
        mine = [r for r in rows if r["split"] == split]
        if not mine:
            continue
        positive = sum(is_important(r["D"], threshold) for r in mine)
        episode_count = len({r["episode"] for r in mine})
        need = supplement["minimum_per_class"].get(split, "")
        enough = ""
        if split in ORDER:
            enough = int(min(positive, len(mine) - positive) >= need
                         and (split != "test" or episode_count >= supplement["minimum_test_episodes"]))
        out.append(dict(split=split, episodes=episode_count, states=len(mine), important=positive, other=len(mine) - positive,
                        important_by_D_cv=sum(is_important(r["D_cv"], threshold) for r in mine),
                        min_sets=min(r["sets"] for r in mine), needed_per_class=need, enough=enough))
    return out


def run(folders, out, root=ROOT, open_test=False):
    plan, supplement = load(root), load_supplement(root)
    threshold = float(plan["metrics"]["important_state"].split(">=")[1])
    states, branches, excluded = merge(folders, supplement)
    states, duplicates = remove_duplicates(states)
    out.mkdir(parents=True, exist_ok=True)
    if open_test and (out / "test_opened.json").exists():
        raise FileExistsError("Nhãn test đã mở một lần")
    if not open_test:
        # Trạng thái test vẫn được dùng để phát hiện ảnh trùng ở trên. Chỉ nhãn bị giữ lại.
        states = {k: s for k, s in states.items() if s["split"] != "test"}
    clean, rejected = validate([b for b in branches if b["state_id"] in states], states.values())
    rows = []
    for key, s in sorted(states.items()):
        sets = clean.get(key, {})
        need = supplement["samples"].get(s["split"], {}).get("min_sets", 1)
        if len(sets) >= need:
            rows.append(state_metrics(s, sets))
        else:
            excluded.append(dict(state_id=key, split=s["split"], reason=f"mới có {len(sets)}/{need} bộ đủ bảy hành động"))
    excluded += duplicates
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
              f"| {'chỉ để thử mã' if s['enough'] == '' else 'đủ hai lớp' if s['enough'] else 'CHƯA ĐỦ, cần ' + str(s['needed_per_class']) + ' mỗi lớp'}")
    print(f"Loại {len(excluded)} trạng thái, xem excluded.csv")


if __name__ == "__main__":
    main()
