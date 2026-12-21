"""Prepare the V2 handoff. Never export labels or control outcomes for test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from scripts.ppo_validation.check_splits import run
from scripts.ppo_validation.decision_metrics import read, write
from scripts.ppo_validation.train_test_sampling import episodes, load_supplement

PUBLIC = Path("results/ppo-adaptive/hien-v2/wave1")
STATE_FIELDS = ("state_id checkpoint episode prefix_seed noops step obs_hash split "
                "p0 p1 p2 p3 p4 p5 p6 entropy critic proposed x y target_x status").split()


def check_part(folder, split, part):
    expected = {f"{r['checkpoint']}-{r['prefix_seed']}-{j}": (r, x)
                for r in episodes(split, part) for j, x in enumerate(r["marks"], 1)}
    states = read(folder / "states.csv")
    if len(states) != len(expected) or {s["state_id"] for s in states} != set(expected):
        raise ValueError(f"{folder}: thiếu hoặc trùng mốc")
    needed = set()
    hashes = {}
    for s in states:
        key = s["state_id"]
        row, mark = expected[key]
        if (s["checkpoint"] != row["checkpoint"] or int(s["prefix_seed"]) != row["prefix_seed"]
                or float(s["target_x"]) != mark or s["status"] not in {"ok", "not_reached", "same_step"}):
            raise ValueError(f"Sai giao thức {key}")
        if s["status"] == "ok":
            hashes[key] = s["obs_hash"]
            needed.update((key, seed, a) for seed in row["seeds"] + row["extra_seeds"] for a in range(7))
    # Only check branch identifiers and integrity. Do not inspect outcomes.
    count = len(needed)
    with (folder / "branches.csv").open(encoding="utf-8", newline="") as f:
        for b in csv.DictReader(f):
            k = b["state_id"], int(b["continuation_seed"]), int(b["action"])
            if k not in needed or b["obs_hash"] != hashes[k[0]] or b["valid"] not in ("1", "True", "true"):
                raise ValueError(f"Nhánh lặp hoặc sai {k}")
            needed.remove(k)
    if needed:
        raise ValueError(f"{folder}: thiếu {len(needed)} nhánh")
    with np.load(folder / "features.npz", allow_pickle=False) as data:
        ids, x = data["state_id"].tolist(), data["features"]
        if set(ids) != set(hashes) or x.shape != (len(hashes), 512) or not np.isfinite(x).all():
            raise ValueError(f"{folder}: đặc trưng không khớp")
    return states, dict(zip(ids, x)), count


def prepare(base, dest):
    load_supplement()
    base = base.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Dùng thư mục mới để tránh lẫn dữ liệu cũ")
    public = []
    groups = {}
    totals = {}
    with TemporaryDirectory() as tmp:
        blind = Path(tmp)
        for split, n in (("train", 3), ("validation", 1), ("test", 2)):
            rows, vectors, count, branches = [], {}, 0, []
            for i in range(1, n+1):
                name = split if n == 1 else f"{split}_part{i}"
                if split == "test":
                    folder = base / "results/ppo-validation" / name
                else:
                    slug = "cuc-v2-" + name.replace("_", "-") + "-fb5e7dd"
                    folder = base / "outputs" / slug / "branches" / name
                    load_supplement(folder.parent)
                    public.append(folder)
                    branches.extend(read(folder / "branches.csv"))
                    if split == "validation":
                        original = read(folder / "branches_original.csv")
                        if original != [b for b in branches if 4201 <= int(b["continuation_seed"]) <= 4205]:
                            raise ValueError("Khác bản validation trước khi bổ sung seed")
                states, features, size = check_part(folder, split, (i, n))
                rows.extend(states)
                vectors.update(features)
                count += size
            if split == "test":
                # check_splits only needs the hashes to exclude duplicate test images.
                write(blind/"states.csv", [{k: s[k] for k in STATE_FIELDS} for s in rows])
                (blind/"branches.csv").write_text("state_id,continuation_seed,action\n")
            groups[split] = rows, vectors, branches
            totals[split] = dict(episodes=len(rows)//2, marks=len(rows), reached=len(vectors), branches=count)
        metrics, summary, excluded = run([*public, blind], dest)
    if (dest/"rejected.csv").exists() or any("bộ đủ" in s["reason"] for s in excluded):
        raise ValueError("Có bộ không hợp lệ")
    excluded_ids = {s["state_id"] for s in excluded}
    for split, (states, features, branches) in groups.items():
        out = dest / split
        out.mkdir()
        kept = [s for s in states if s["state_id"] not in excluded_ids]
        ids = [s["state_id"] for s in kept]
        if split == "test":
            kept = [{k: s[k] for k in STATE_FIELDS} for s in kept]
        else:
            rows = [m for m in metrics if m["split"] == split]
            if set(ids) != {r["state_id"] for r in rows}:
                raise ValueError(f"Sai danh sách {split}")
            write(out/"metrics.csv", rows)
            write(out/"branches.csv", [b for b in branches if b["state_id"] not in excluded_ids])
            if split == "validation":
                write(out/"branches_original.csv", original)
        write(out/"states.csv", kept)
        np.savez_compressed(out/"features.npz", state_id=np.array(ids),
                            features=np.stack([features[k] for k in ids]))
        totals[split].update(kept=len(ids), kept_episodes=len({s["prefix_seed"] for s in kept}))
    (dest/"counts.json").write_text(json.dumps(totals, indent=2)+"\n")
    print(totals, summary)


def bundle(dest, path):
    names = ["metrics.csv", "split_summary.csv", "excluded.csv", "counts.json",
             "validation/branches_original.csv"]
    for split in ("train", "validation", "test"):
        names.extend([split+"/states.csv", split+"/features.npz"])
        if split != "test":
            names.extend([split+"/branches.csv", split+"/metrics.csv"])
    if set(read(dest/"test/states.csv")[0]) != set(STATE_FIELDS):
        raise ValueError("Trường ngoài danh sách trắng")
    if any(r["split"] not in ("train", "validation") for r in read(dest/"metrics.csv")):
        raise ValueError("Sai tập trong metrics")
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for name in names:
            if (dest/name).is_file():
                z.write(dest/name, name)
        for name in ("protocol.json", "protocol_supplement.json"):
            z.write(Path("results/ppo-validation")/name, name)
        z.write("results/ppo-adaptive/cuc/predictor-splits-v1.csv", "predictor-splits-v1.csv")
        if (dest/"README.md").exists():
            z.write(dest/"README.md","README.md")
        z.writestr("SHA256SUMS", "".join(f"{hashlib.sha256(z.read(n)).hexdigest()}  {n}\n" for n in z.namelist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path, default=PUBLIC)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    if args.base:
        prepare(args.base, args.out)
    if args.zip:
        bundle(args.out, args.zip)
