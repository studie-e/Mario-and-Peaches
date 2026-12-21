"""Bản bổ sung giao thức: 100 lượt gốc của mô hình dự đoán, theo mục 6.1 của kế hoạch nhóm.

    python -m scripts.ppo_validation.train_test_sampling     # khóa protocol_supplement.json, không ghi đè

Checkpoint, seed và mốc x đọc thẳng từ bảng của nhóm, không rút lại trong mã. `protocol.json` giữ nguyên.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from scripts.ppo_validation.experiment_protocol import ROOT, code_digest

FILE = "protocol_supplement.json"
TABLE = Path("results/ppo-adaptive/cuc/predictor-splits-v1.csv")
NAMES = {"train": "discovery", "validation": "validation", "test": "final"}
SUPPLEMENT = {
    "version": 2,
    "source": "Mục 6.1 trong docs/ke-hoach-phan-cong-ppo-tu-dieu-chinh.md",
    "replaces": {"version": 1, "locked_at": "2026-12-22T00:38:18+07:00", "commit": "f46a8a7",
                 "reason": "Bản 1 khác mục 6.1 về số lượt, seed bổ sung, nhãn, cách dùng pilot và ảnh trùng. "
                           "Mã của bản 1 còn rút mốc x bằng số nguyên nên khác bảng 100 lượt."},
    "seen_before_lock": "Ba ca minh họa, 12 seed của Chi-21 và toàn bộ 840 nhánh pilot của Hiền. "
                        "Chưa xem kết quả nào của các lượt 50000, 60000, 70000.",
    "table": TABLE.as_posix(),
    "names": NAMES,
    "samples": {
        "train": {"episodes": 60, "max_states": 120, "max_branches": 4200, "min_sets": 5},
        "validation": {"episodes": 12, "max_states": 24, "max_branches": 1680, "min_sets": 10},
        "test": {"episodes": 28, "max_states": 56, "max_branches": 3920, "min_sets": 10},
    },
    "state_rule": "Bước đầu tiên có x >= mốc trong bảng. Không tới thì ghi not_reached, không rút lại. "
                  "Cùng một bước vượt cả hai mốc thì chỉ tính một trạng thái, trạng thái thứ hai ghi same_step.",
    "validation_seeds": "Chạy đủ 4201-4205, lưu riêng branches_original.csv, rồi chạy 4206-4210 cho mọi trạng thái đủ điều kiện, "
                        "bất kể điểm.",
    "pilot": {"seen_checkpoints": ["B11", "C11", "C33"], "holdout_checkpoints": ["B22"],
              "use": "Để thử mã. Tách khỏi 100 lượt, không vào train, validation hay test. B22 báo riêng."},
    "label": {"primary": "D >= 0.5", "secondary": "D_cv >= 0.5",
              "resolution": "Chênh ít nhất 3/5 ở train và 5/10 ở validation, test. Báo thêm sai số dự đoán D liên tục.",
              "D_cv": "Bỏ từng seed ra để đo. Chọn hành động tốt nhất và kém nhất trên các seed còn lại, "
                      "lấy hiệu trên seed bị bỏ, rồi trung bình.",
              "caution": "D thiên cao khi ít lần lặp nên luôn báo kèm D_cv. Mô phỏng bảy hành động độc lập cùng thắng 50%: "
                         "với 5 seed, D >= 0,5 ở 68% trạng thái, D_cv >= 0,5 ở 11%. Với 10 seed là 29% và 8%."},
    "features": "Đặc trưng 512 chiều của bộ mã hóa chung đóng băng, checkpoint 1-4 ở search.source_checkpoint. "
                "Cùng bộ mã hóa với pilot của Hiền. Chuẩn hóa chỉ bằng thống kê train.",
    "duplicates": "Cùng obs_hash ở hai tập thì giữ ở tập thu trước theo thứ tự train, validation, test. Bỏ ở tập sau và ghi số mẫu bị loại.",
    "minimum_per_class": {"train": 10, "validation": 3, "test": 5},
    "minimum_per_class_use": "Mức Cúc dùng để ghi 'thiếu dữ liệu' trong báo cáo. Không dùng để thêm lượt.",
    "minimum_test_episodes": 10,
    "test_order": ["Giao Linh chỉ states.csv và features.npz của test. Cúc giữ branches.csv.",
                   "Linh khóa trọng số, bộ chuẩn hóa và quy tắc dự đoán, giao SHA-256 và predictions.csv. Chi kiểm khi tải mô hình.",
                   "Cúc mở nhãn test một lần bằng check_splits --open-test rồi chấm."],
    "report": "Báo riêng 21 lượt từ B11, C11, C33 và 7 lượt B33. Kết quả B33 mang tính thăm dò. "
              "Thiếu lớp hoặc ít mẫu thì ghi giới hạn, không chọn lại mô hình bằng test.",
}


def lock(root=ROOT):
    path = Path(root) / FILE
    if path.exists():
        raise FileExistsError(f"{path} đã khóa")
    data = dict(SUPPLEMENT, locked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                protocol_sha256_lf=code_digest(Path(root) / "protocol.json"), table_sha256_lf=code_digest(TABLE))
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def load_supplement(root=ROOT):
    data = json.loads((Path(root) / FILE).read_text(encoding="utf-8"))
    changed = [k for k, v in SUPPLEMENT.items() if data.get(k) != v]
    changed += [name for name, path in (("protocol", Path(root) / "protocol.json"), ("table", TABLE))
                if data.get(name + "_sha256_lf") != code_digest(path)]
    if changed:
        raise ValueError(f"Bản bổ sung khác mã, protocol.json hoặc bảng 100 lượt: {changed}")
    return data


def episodes(split, part=(1, 1)):
    """Các lượt của một tập theo thứ tự bảng. part = (k, n) lấy phần thứ k trong n phần bằng nhau."""
    k, n = part
    if not 1 <= k <= n:
        raise ValueError(f"Phần {k}/{n} không hợp lệ")
    seeds = lambda text: [int(s) for s in text.split("|") if s]
    with TABLE.open(newline="", encoding="utf-8") as stream:
        rows = [dict(checkpoint=r["checkpoint"], prefix_seed=int(r["prefix_seed"]), marks=[float(r["x1"]), float(r["x2"])],
                     seeds=seeds(r["continuation_seeds"]), extra_seeds=seeds(r["supplement_seeds"]))
                for r in csv.DictReader(stream) if r["split"] == NAMES[split]]
    return rows[len(rows) * (k - 1) // n:len(rows) * k // n]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    print("Đã khóa", lock(parser.parse_args().root))
