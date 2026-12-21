"""Bản bổ sung giao thức cho tập train và test của mô hình dự đoán.

    python -m scripts.ppo_validation.train_test_sampling     # khóa protocol_supplement.json, không ghi đè

`protocol.json` giữ nguyên. Tệp này chỉ thêm số lượt, seed tiếp diễn, cách ước lượng nhãn và cách dùng pilot của Hiền.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path

from scripts.ppo_validation.experiment_protocol import ROOT, code_digest

FILE = "protocol_supplement.json"
SUPPLEMENT = {
    "names": {"train": "discovery trong protocol.json", "validation": "validation", "test": "final trong protocol.json"},
    "seen_before_lock": "Ba ca minh họa, 12 seed của Chi-21, và bốn bộ một seed của pilot trong REPORT.md của Hiền "
                        "(B11-6201-1, B11-6201-2, C11-6201-1, C11-6201-2). Chưa xem kết quả nào từ các seed lượt bên dưới.",
    "state_rule": "Giữ quy tắc validation_sample.state_rule: hai vị trí x* rút trước cho mỗi lượt.",
    "x_ranges": [[400, 1700], [1700, 2900]],
    "samples": {
        "train": {"first_prefix_seed": 50000, "episodes_per_batch": 24, "max_batches": 4,
                  "checkpoint_order": ["B11", "C11", "C33"], "continuation_seeds": [4301, 4302, 4303, 4304, 4305],
                  "branches_per_batch": 1680},
        "test": {"first_prefix_seed": 70000, "episodes_per_batch": 24, "max_batches": 1,
                 "checkpoint_order": ["B11", "C11", "C33", "B33"], "continuation_seeds": list(range(4401, 4411)),
                 "branches_per_batch": 3360},
    },
    "batch_rule": "Chạy train theo từng đợt 24 lượt. Thêm đợt khi lớp ít hơn có dưới 10 trạng thái trong train, tối đa 4 đợt. "
                  "Chỉ nhìn nhãn train để quyết định. Test cố định một đợt, không thêm lượt sau khi mở.",
    "pilot": {"owner": "Hiền", "prefix_seeds": [6201, 6202, 6203], "state_rule": "x đầu tiên >= 1900 và >= 2400",
              "continuation_seeds": [4101, 4102, 4103, 4104, 4105],
              "train_checkpoints": ["B11", "C11", "C33"], "external_checkpoints": ["B22"],
              "use": "B11, C11, C33 vào train. B22 là kiểm tra bên ngoài, báo riêng, không gộp vào test, "
                     "không dùng để chọn mô hình hay ngưỡng."},
    "label": {"primary": "D_cv >= 0.5", "secondary": "D >= 0.5",
              "D_cv": "Bỏ từng seed ra để đo. Chọn hành động tốt nhất và kém nhất trên các seed còn lại, "
                      "lấy hiệu trên seed bị bỏ, rồi trung bình.",
              "reason": "D cắm thẳng gán nhầm nhiều khi ít lần lặp. Mô phỏng bảy hành động độc lập cùng thắng 50%: "
                        "với 5 seed, D >= 0,5 ở 68% trạng thái, D_cv >= 0,5 ở 11%. Với 10 seed là 29% và 8%."},
    "features": "Đặc trưng 512 chiều của bộ mã hóa chung đóng băng, checkpoint 1-4 ở search.source_checkpoint. "
                "Cùng bộ mã hóa với pilot của Hiền. Chuẩn hóa chỉ bằng thống kê train.",
    "minimum_per_class": {"train": 10, "validation": 3, "test": 5},
    "minimum_test_episodes": 10,
    "duplicates": "Cùng obs_hash ở hai tập thì giữ ở test, rồi validation, rồi train. Bỏ ở tập còn lại và ghi lý do.",
    "test_order": ["Hiền chạy nhánh test, giao Linh chỉ states.csv và features.npz.",
                   "Linh đóng băng mô hình, giao SHA-256 và predictions.csv cho test.",
                   "Cúc mở nhãn test một lần bằng check_splits --open-test rồi chấm."],
    "report": "Báo riêng B11/C11/C33 (lượt mới, checkpoint đã gặp) và B33 (checkpoint chưa gặp). "
              "Thiếu một lớp hoặc không đủ số tối thiểu thì ghi thiếu dữ liệu.",
}


def lock(root=ROOT):
    path = Path(root) / FILE
    if path.exists():
        raise FileExistsError(f"{path} đã khóa")
    data = dict(SUPPLEMENT, locked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                protocol_sha256_lf=code_digest(Path(root) / "protocol.json"))
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def load_supplement(root=ROOT):
    data = json.loads((Path(root) / FILE).read_text(encoding="utf-8"))
    changed = [k for k, v in SUPPLEMENT.items() if data[k] != v]
    if changed or data["protocol_sha256_lf"] != code_digest(Path(root) / "protocol.json"):
        raise ValueError(f"Bản bổ sung khác mã hoặc khác protocol.json: {changed}")
    return data


def sample(supplement, split, batch=0):
    """Trả mẫu cùng dạng với validation_sample trong protocol.json."""
    s = supplement["samples"][split]
    if not 0 <= batch < s["max_batches"]:
        raise ValueError(f"{split} chỉ có đợt 0 đến {s['max_batches'] - 1}")
    first = s["first_prefix_seed"] + batch * s["episodes_per_batch"]
    return dict(prefix_seeds=list(range(first, first + s["episodes_per_batch"])), x_ranges=supplement["x_ranges"],
                checkpoint_order=s["checkpoint_order"], continuation_seeds=s["continuation_seeds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    print("Đã khóa", lock(parser.parse_args().root))
