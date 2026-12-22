"""Khóa giao thức của Cúc trước khi xem kết quả. Từ gốc repo: python -m scripts.ppo_validation.experiment_protocol

Mọi seed, cách chia tập, quy tắc chọn trạng thái, ngưỡng và ngân sách nằm ở đây. Lệnh trên ghi
`protocol.json` kèm SHA-256 của mã và checkpoint. Nó từ chối ghi đè bản đã khóa.
"""
import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

ROOT = Path("results/ppo-validation")
TEAM = "results/ppo-team-20261220"
ACTIONS = ["thả nút", "phải", "phải+A", "phải+B", "phải+A+B", "A", "trái"]

CHECKPOINTS = {
    "Chi": "runs/4-2/chi/checkpoint_1m.pt",
    "B11": f"{TEAM}/4-2-B-s11/checkpoints/step_001003520.pt",
    "C11": f"{TEAM}/4-2-C-s11/checkpoints/step_001003520.pt",
    "C33": f"{TEAM}/4-2-C-s33/checkpoints/step_001003520.pt",
    "B33": f"{TEAM}/4-2-B-s33/checkpoints/step_001003520.pt",
    # Thêm cho tập giữ riêng 2 (holdout2.py). protocol.json đã khóa chỉ băm 5 bản trên, holdout2/protocol.json băm cả 8.
    **{n: f"{TEAM}/4-2-{n[0]}-s{n[1:]}/checkpoints/step_001003520.pt" for n in ("A11", "A22", "A33", "B22", "C22")},
}

PROTOCOL = {
    "owner": "Cúc",
    "base_commit": "2a6fb06",
    "level": "4-2",
    "actions": ACTIONS,
    "max_agent_steps": 3000,
    "splits": {
        "illustration": {
            "cases": ["B11-01", "Chi-02", "Chi-21"],
            "use": "Ba ca đã chọn sau khi thử nhiều phương án. Không đưa vào tập xác nhận.",
        },
        "discovery": {"prefix_seeds": [50000, 50999], "checkpoints": ["B11", "C11", "C33"],
                      "use": "Tìm giả thuyết, train mô hình dự đoán."},
        "validation": {"prefix_seeds": [60000, 60999], "checkpoints": ["B11", "C11", "C33"],
                       "use": "Chọn phương pháp và ngưỡng."},
        "final": {"prefix_seeds": [70000, 70999], "checkpoints": ["B11", "C11", "C33", "B33"],
                  "holdout_checkpoint": "B33",
                  "use": "Chỉ mở một lần sau khi khóa mô hình dự đoán. B33 thắng 40/60 nên q còn biến thiên, "
                         "và chưa dùng để phân tích phân nhánh hay chọn mô hình."},
        "unit": "Cả lượt gốc (checkpoint, prefix_seed) nằm trong đúng một tập.",
    },
    "chi21": {
        "state_id": "Chi-21", "checkpoint": "Chi", "episode": 21, "step": 242, "noops": 5,
        "reference": "runs/4-2/chi/evaluation_100.json",
        "expected_control": {"flag": 1, "steps": 422, "end_x": 3161, "proposed": 4},
        "seeds_select": list(range(4101, 4111)),
        "seeds_estimate": list(range(4111, 4131)),
        "morning_seeds": [4101, 4102, 4103, 4104, 4105],
        "contrast": {"original": 4, "replacement": 3, "test": "McNemar chính xác hai phía trên cặp cùng seed"},
        "omnibus": "Cochran Q, p bằng hoán vị nhãn hành động trong từng seed, 20.000 lần, seed 0",
    },
    "validation_sample": {
        "prefix_seeds": list(range(60000, 60012)),
        "checkpoint_order": ["B11", "C11", "C33"],
        "states_per_episode": 2,
        "state_rule": "Với mỗi prefix_seed, rút x* ~ U(400,1700) và x* ~ U(1700,2900) bằng default_rng([prefix_seed, 1]). "
                      "Lấy bước đầu tiên có x >= x*. Rút trước khi chạy lượt, không nhìn kết quả lượt. "
                      "Không tới x* thì ghi not_reached, không rút lại.",
        "x_ranges": [[400, 1700], [1700, 2900]],
        "continuation_seeds": [4201, 4202, 4203, 4204, 4205],
        "limits": "24 trạng thái từ 12 lượt. Đủ kiểm đường chạy và ước lượng độ lớn, chưa đủ kết luận về dự đoán.",
    },
    "metrics": {
        "H": "-sum pi ln pi, 0 ln 0 = 0",
        "D": "max q - min q (ước lượng cắm thẳng, thiên cao khi ít lần lặp)",
        "R": "max q - sum pi q (ước lượng cắm thẳng, thiên cao khi ít lần lặp)",
        "R_split": "Chọn hành động tốt nhất trên seeds_select, đo chênh lệch trên seeds_estimate. Có thể âm.",
        "R_cv": "Bỏ từng seed ra để đo, chọn hành động trên các seed còn lại, lấy trung bình. Có thể âm.",
        "ties": "Hòa thì lấy trung bình đều các hành động đồng hạng.",
        "q_interval": "Wilson 95%",
        "state_interval": "Bootstrap ghép cặp theo seed tiếp diễn, 10.000 lần, seed 0",
        "population_interval": "Bootstrap theo lượt gốc, 10.000 lần, seed 0",
        "important_state": "D >= 0.5",
        "min_sets_to_rank": 10,
    },
    "validity": {
        "key": ["state_id", "continuation_seed", "action"],
        "rules": ["Đủ bảy hành động trên cùng seed", "Cùng obs_hash với states.csv", "stop_reason khác interrupted",
                  "Bản trùng y hệt giữ một dòng. Bản trùng mâu thuẫn loại cả bộ."],
        "stop": ["Lượt đối chứng không khớp bản ghi thì dừng ca đó, không đổi seed.",
                 "Chỉ so bộ đủ bảy hành động. Báo số bộ thiếu và lý do."],
    },
    "search": {
        "base_config": f"{TEAM}/configs/4-2-B-s11.yaml",
        "source_checkpoint": "best_models/1-4/selected-20261204/checkpoint.pt",
        "space": {"algo.lr": [5e-5, 5e-4], "algo.ent_coef": [0.003, 0.03], "scale": "log"},
        "baseline": {"algo.lr": 2.5e-4, "algo.ent_coef": 0.01},
        "trial_steps": 602112,
        "budget_reason": "Trong 9 bản cũ, tỷ lệ cờ train gần 0 tới khoảng 500.000 bước. Ngắn hơn thì mục tiêu phẳng.",
        "n_init": 5, "n_adaptive": 5,
        "arms": "Hai nhánh dùng chung 5 điểm khởi đầu. Mỗi nhánh thêm 5 lượt, tổng 10 lượt mỗi nhánh.",
        "train_seeds": list(range(1000, 1010)),
        "train_seed_rule": "Lượt thứ j của hai nhánh dùng cùng seed train 1000+j.",
        "validation": {"seeds": [8101, 8102], "episodes": 20},
        "objective": "Tổng cờ / 40 trên hai seed validation, bộ chấm gốc, không shaping.",
        "surrogate": "Gaussian Process Matern 5/2 trên (ln lr, ln beta), nhiễu ước lượng bằng hợp lý biên, sàn 0.05",
        "acquisition": "Expected Improvement trên lưới 41 x 41, mốc là trung bình hậu nghiệm lớn nhất tại điểm đã thử",
        "recommend": "Điểm đã thử có trung bình hậu nghiệm lớn nhất, cùng quy tắc cho cả hai nhánh",
        "random_seed": 20261222,
        "flag_bonus_check": {"values": [5, 30], "train_seed": 1000,
                             "note": "Tùy chọn, tách riêng, so với lượt khởi đầu số 0 (thưởng cờ 10)."},
    },
    "final_eval": {
        "arms": ["baseline", "bayes", "random"],
        "train_seeds": [201, 202, 203], "train_steps": 1003520,
        "eval_seeds": [9001, 9002, 9003], "episodes": 20,
        "checkpoint_rule": "Chỉ chấm checkpoint cuối. Giữ mọi bản thất bại trong bảng.",
        "comparison": "Chênh lệch ghép cặp theo seed train. Với 3 cặp, p hai phía nhỏ nhất của phép đảo dấu là 0,25, "
                      "nên báo từng cặp, không tuyên bố có ý nghĩa thống kê.",
    },
    "cost": "Bảng chính cộng bước train, phát lại tiền tố, phân nhánh và validation. Chấm cuối ghi riêng.",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_digest(path):
    """Băm theo LF để bản checkout trên Windows và Linux cho cùng giá trị."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(root=ROOT):
    data = json.loads((Path(root) / "protocol.json").read_text(encoding="utf-8"))
    for key, value in PROTOCOL.items():
        if data[key] != json.loads(json.dumps(value)):
            raise ValueError(f"protocol.json khác mã ở mục {key}. Không sửa giao thức sau khi khóa.")
    return data


def verify_code(data):
    """Mã huấn luyện, bộ chấm và cấu hình nền phải đúng bản đã khóa."""
    wrong = [p for p, expected in data["code_sha256_lf"].items() if code_digest(p) != expected]
    if wrong:
        raise ValueError(f"Khác bản đã khóa: {wrong}")


def lock(root=ROOT):
    path = Path(root) / "protocol.json"
    if path.exists():
        raise FileExistsError(f"{path} đã khóa")
    path.parent.mkdir(parents=True, exist_ok=True)
    code = [*sorted(Path("mario_ppo").glob("*.py")), Path(PROTOCOL["search"]["base_config"])]
    data = dict(PROTOCOL,
                locked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                head=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                packages={p: version(p) for p in ["torch", "gymnasium", "mo-gymnasium", "numpy", "nes-py",
                                                  "opencv-python-headless"]},
                checkpoint_sha256={k: digest(p) for k, p in CHECKPOINTS.items()},
                source_sha256=digest(PROTOCOL["search"]["source_checkpoint"]),
                code_sha256_lf={p.as_posix(): code_digest(p) for p in code})
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    print("Đã khóa", lock(parser.parse_args().root))
