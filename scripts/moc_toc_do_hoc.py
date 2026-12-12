"""Tìm bước đầu tiên một lần chạy đạt các mốc tốc độ học, đọc từ progress.csv.

Các cột x_pos và flag_rate trong progress.csv là trung bình của 100 lượt train gần nhất
(có mẹo huấn luyện nếu cấu hình bật, có NOOP ngẫu nhiên), không phải kết quả chấm Mục 4.

    python scripts/moc_toc_do_hoc.py runs/1-4/cuc-tu-dau-g099-seed1-2m runs/1-4/cuc-chuyen-giao-g099-seed1-2m
"""

import csv
import sys
from pathlib import Path

MOC = (("x_pos", 2000.0), ("flag_rate", 0.5), ("flag_rate", 0.8), ("flag_rate", 0.95))


def first_step(rows, key, threshold):
    for r in rows:
        if r.get(key) not in (None, "") and float(r[key]) >= threshold:
            return int(r["global_step"])
    return None


def main(runs):
    print("run," + ",".join(f"{k}>={t}" for k, t in MOC) + ",entropy_dau,entropy_cuoi,flag_rate_cuoi,x_pos_cuoi")
    for run in runs:
        with (Path(run) / "progress.csv").open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        cells = [first_step(rows, k, t) for k, t in MOC]
        last = rows[-1]
        print(",".join([run, *("" if c is None else str(c) for c in cells),
                        rows[0]["entropy"], last["entropy"], last["flag_rate"], last["x_pos"]]))


if __name__ == "__main__":
    main(sys.argv[1:])
