"""Tập giữ riêng 2: chấm MLP dữ liệu cũ và MLP dữ liệu cũ + mới của Linh trên cùng trạng thái chưa ai xem nhãn.

Giao thức đọc ở results/ppo-validation/holdout2/PROTOCOL.md. Chạy từ gốc repo.

    python -m scripts.ppo_validation.holdout2 lock                        # ghi protocol.json, episodes.csv; không ghi đè
    python -m scripts.ppo_validation.holdout2 collect --checkpoint A22    # Linux/WSL hoặc Kaggle, log không in số cờ
    python -m scripts.ppo_validation.holdout2 export --data <thư mục thu> ... --out <thư mục giao Linh>
    python -m scripts.ppo_validation.holdout2 lock-predictions --predictions predictions.csv --manifest manifest.json
    python -m scripts.ppo_validation.holdout2 score --data <thư mục thu> ... --known <thư mục dữ liệu khác> ... \\
        --predictions predictions.csv --manifest manifest.json --private <thư mục riêng, ngoài Git>

`score` chỉ chạy một lần, sau `lock-predictions`. Bảng công khai ghi vào results/ppo-validation/holdout2/,
nhãn từng trạng thái ghi vào thư mục riêng.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from scripts.ppo_validation.decision_metrics import is_important, read, state_metrics, validate, write
from scripts.ppo_validation.experiment_protocol import CHECKPOINTS, PROTOCOL, ROOT, code_digest, digest, load

DIR = ROOT / "holdout2"
PRIVATE = Path("results/ppo-validation/holdout2-PRIVATE")  # *PRIVATE* bị .gitignore bỏ qua
SPLIT = "holdout2"
ORDER = ["B11", "C11", "C33", "A11", "A33", "A22", "B33", "C22"]
GROUPS = {"cũ": ["B11", "C11", "C33"], "thêm mới": ["A11", "A33"], "chưa train": ["A22", "B33", "C22"]}
FIRST_SEED, PER_CHECKPOINT = 54000, 6
SEEDS = list(range(4801, 4811))
REQUIRED = ["mlp_cu", "mlp_cu_moi"]
BASELINES = ["entropy thấp", "entropy cao"]
EXPORT_FIELDS = ["state_id", "checkpoint", "episode", "prefix_seed", "noops", "step", "obs_hash", "split",
                 *[f"p{i}" for i in range(7)], "entropy", "critic", "proposed", "x", "y", "target_x", "status"]

PLAN = {
    "name": SPLIT,
    "owner": "Cúc",
    "version": 1,
    "question": "Thêm dữ liệu A11/A33 của Hiền vào train làm PR-AUC của MLP tăng hay giảm, đo trên cùng một tập giữ riêng.",
    "base_protocol": "results/ppo-validation/protocol.json",
    "level": "4-2",
    "checkpoints": {n: CHECKPOINTS[n] for n in ORDER},
    "groups": GROUPS,
    "group_reason": {
        "cũ": "Có trong train Wave 1 của cả hai mô hình.",
        "thêm mới": "Hiền chỉ thêm dữ liệu train từ A11, A33. Chỉ mlp_cu_moi gặp hai checkpoint này.",
        "chưa train": "Không mô hình nào được train hay chọn bằng A22, B33, C22. A22 thắng 0/60, B33 40/60, C22 54/60.",
    },
    "episodes": {"prefix_seeds": [FIRST_SEED, FIRST_SEED + PER_CHECKPOINT * len(ORDER) - 1],
                 "rule": "Lượt thứ i dùng prefix_seed 54000 + i và checkpoint ORDER[i mod 8], i = 0..47. "
                         "Mỗi checkpoint 6 lượt. Xen kẽ để một phần chạy dở vẫn đều giữa các checkpoint.",
                 "order": ORDER},
    "state_rule": "Hai mốc x mỗi lượt, rút trước khi chạy: default_rng([prefix_seed, 2]) lấy U(400, 1700) rồi U(1700, 2900). "
                  "NOOP đầu lượt default_rng(prefix_seed).integers(0, 31). Trạng thái là bước đầu tiên có x >= mốc. "
                  "Không tới thì not_reached, cùng bước với mốc trước thì same_step. Không rút lại, không thay lượt.",
    "continuation_seeds": SEEDS,
    "min_sets": 10,
    "max_agent_steps": 3000,
    "max_branches": PER_CHECKPOINT * len(ORDER) * 2 * 7 * len(SEEDS),
    "reserved": {
        "prefix_seeds": [54000, 54999],
        "continuation_seeds": [4801, 4899],
        "never_train_checkpoints": GROUPS["chưa train"],
        "rule": "Không trạng thái nào thuộc ba mục trên được dùng để fit, chọn mô hình, chọn ngưỡng hay dừng sớm. "
                "Kể cả 14 trạng thái B33 trong test Wave 1.",
    },
    "training_data": {
        "cu": "Wave 1 train 116 trạng thái (B11, C11, C33). Validation Wave 1 22 trạng thái chỉ để chọn hoặc dừng sớm, như bản V2.",
        "moi": "Thêm Wave 2 A11/A33 (46 trạng thái, seed 52000-52023) và dữ liệu bổ sung A11/A33 của Hiền "
               "(seed 53000-53031, tiếp diễn 4701-4710).",
        "not_allowed": "Test Wave 1 (seed 70000-70027) không vào train của mô hình nào, để hiệu hai mô hình chỉ do dữ liệu A11/A33.",
        "same_recipe": "Cùng kiến trúc MLP, đầu vào 512 chiều, bộ chuẩn hóa fit trên train của chính điều kiện đó, "
                       "cùng siêu tham số, seed train và quy tắc dừng. Không chọn lại kiến trúc bằng tập này.",
    },
    "label": {"primary": "D >= 0.5", "secondary": "D_cv >= 0.5",
              "note": "10 seed tiếp diễn × 7 hành động. Trạng thái thiếu bộ đủ bảy hành động thì không chấm, ghi số bị loại."},
    "duplicates": "Trạng thái có obs_hash trùng bất kỳ dữ liệu nào khác của nhóm (Wave 1, Wave 2, bổ sung, pilot, demo) "
                  "bị loại trước khi mở nhãn.",
    "models": {"required": REQUIRED,
               "optional": "Tên khác, ví dụ mlp_v2 (bản đã khóa sha 15eec777...) hoặc mlp_cu_r2, mlp_cu_moi_r2 "
                           "cho seed train khác. Báo cạnh bảng chính, không đổi kết luận chính.",
               "baselines": "Cúc tự tính từ states.csv: entropy thấp = -H, entropy cao = H của mạng đang điều khiển."},
    "metrics": {
        "pr_auc": "Average precision, điểm bằng nhau tính chung một ngưỡng (như evaluate_predictions).",
        "positive_rate": "Tỷ lệ trạng thái dương, cũng là PR-AUC kỳ vọng của điểm hằng.",
        "interval": "Bootstrap theo lượt gốc (checkpoint, prefix_seed), phân tầng theo checkpoint, 10.000 lần, seed 0, "
                    "phân vị 2,5 và 97,5. Hiệu hai mô hình tính trên cùng mẫu bootstrap. Bỏ mẫu không có trạng thái dương, "
                    "báo tỷ lệ bị bỏ.",
    },
    "groups_reported": ["tất cả", "cũ", "thêm mới", "chưa train"],
    "conclusive": {"min_positive": 5, "min_negative": 5, "min_episodes": 10, "max_undefined_share": 0.05},
    "primary_contrast": "PR-AUC(mlp_cu_moi) - PR-AUC(mlp_cu), nhãn D, nhóm tất cả.",
    "secondary_contrasts": ["mlp_cu_moi - mlp_cu ở từng nhóm", "mlp_cu - entropy thấp", "mlp_cu_moi - entropy thấp",
                            "Các hiệu trên với nhãn D_cv"],
    "decision": "Nhóm thiếu dữ liệu thì ghi 'thiếu dữ liệu'. Ngược lại: khoảng 95% của hiệu nằm hẳn trên 0 thì 'tăng', "
                "hẳn dưới 0 thì 'giảm', chứa 0 thì 'chưa phân biệt được'. Không thêm lượt, đổi nhãn hay đổi nhóm sau khi mở.",
    "order_of_work": [
        "Cúc khóa file này trước khi Hiền thu dữ liệu bổ sung hoặc tập giữ riêng.",
        "Hiền thu tập giữ riêng bằng collect, giao Cúc cả thư mục, không đưa branches.csv lên Git.",
        "Cúc export states.csv (bỏ cột control_*) và features.npz cho Linh.",
        "Linh train hai điều kiện, dự đoán đủ mọi trạng thái đã export, giao predictions.csv và manifest.json.",
        "Cúc chạy lock-predictions và commit predictions_lock.json trước khi mở nhãn.",
        "Cúc chạy score đúng một lần.",
    ],
    "seen_before_lock": "Toàn bộ Wave 1 (gồm test đã mở lúc 15:20 ngày 22/12), Wave 2 A11/A33, pilot, demo. "
                        "Chưa có dữ liệu nào với prefix_seed 54000-54999 hay seed tiếp diễn 4801-4899. "
                        "Chưa ai chạy A22 hay C22 trong phân nhánh.",
}


# ---- khóa và đọc giao thức -------------------------------------------------------------------------

def episodes():
    rows = []
    for i in range(PER_CHECKPOINT * len(ORDER)):
        seed = FIRST_SEED + i
        rng = np.random.default_rng([seed, 2])
        rows.append(dict(checkpoint=ORDER[i % len(ORDER)], prefix_seed=seed,
                         marks=[float(rng.uniform(400, 1700)), float(rng.uniform(1700, 2900))]))
    return rows


def lock(folder=DIR, hashes=True):
    folder = Path(folder)
    path = folder / "protocol.json"
    if path.exists():
        raise FileExistsError(f"{path} đã khóa")
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / "episodes.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["checkpoint", "prefix_seed", "x1", "x2", "continuation_seeds"])
        for r in episodes():
            writer.writerow([r["checkpoint"], r["prefix_seed"], repr(r["marks"][0]), repr(r["marks"][1]),
                             "|".join(map(str, SEEDS))])
    data = dict(PLAN, locked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                episodes_sha256_lf=code_digest(table))
    if hashes:
        data["checkpoint_sha256"] = {n: digest(p) for n, p in PLAN["checkpoints"].items()}
        data["encoder_sha256"] = digest(PROTOCOL["search"]["source_checkpoint"])
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def load_plan(folder=DIR):
    folder = Path(folder)
    data = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    changed = [k for k, v in PLAN.items() if data.get(k) != json.loads(json.dumps(v))]
    if data.get("episodes_sha256_lf") != code_digest(folder / "episodes.csv"):
        changed.append("episodes.csv")
    if changed:
        raise ValueError(f"holdout2/protocol.json khác mã ở {changed}. Không sửa giao thức sau khi khóa.")
    return data


def plan_rows(checkpoint=None):
    rows = [dict(r, seeds=SEEDS, extra_seeds=[]) for r in episodes()]
    return [r for r in rows if checkpoint in (None, r["checkpoint"])]


# ---- thu dữ liệu (mù) ------------------------------------------------------------------------------

def collect(checkpoint, out, workers):
    from scripts.ppo_validation import seven_action_branches as ab
    data = load_plan()
    load()  # protocol.json gốc: bộ mã hóa, giới hạn bước
    names = [checkpoint] if checkpoint else ORDER
    for name in names:
        if digest(CHECKPOINTS[name]) != data["checkpoint_sha256"][name]:
            raise ValueError(f"Sai SHA-256 {name}")
    if digest(PROTOCOL["search"]["source_checkpoint"]) != data["encoder_sha256"]:
        raise ValueError("Sai SHA-256 bộ mã hóa chung")
    specs = list(ab.sampled_specs(plan_rows(checkpoint), SPLIT))
    ab.collect(specs, SEEDS, Path(out), data["max_agent_steps"], workers, blind=True)
    return specs


# ---- đọc dữ liệu đã thu -----------------------------------------------------------------------------

def read_folders(folders):
    """Ghép các thư mục thu. Kiểm từng trạng thái đúng lượt, đúng mốc và seed trong bảng đã khóa."""
    table = {(r["checkpoint"], r["prefix_seed"]): r for r in episodes()}
    states, branches, features = {}, [], {}
    for folder in map(Path, folders):
        for s in read(folder / "states.csv"):
            row = table.get((s["checkpoint"], int(s["prefix_seed"])))
            if row is None or s["split"] != SPLIT:
                raise ValueError(f"{s['state_id']}: không thuộc bảng tập giữ riêng 2")
            if float(s["target_x"]) not in row["marks"]:
                raise ValueError(f"{s['state_id']}: mốc x {s['target_x']} khác bảng đã khóa")
            if s["state_id"] in states and states[s["state_id"]] != s:
                raise ValueError(f"Trùng state_id {s['state_id']} giữa hai thư mục")
            states[s["state_id"]] = dict(s, episode=f"{s['checkpoint']}-{s['prefix_seed']}")
        if (folder / "branches.csv").exists():
            branches += read(folder / "branches.csv")
        if (folder / "features.npz").exists():
            with np.load(folder / "features.npz", allow_pickle=False) as f:
                features.update(zip(f["state_id"].tolist(), f["features"]))
    bad = {b["continuation_seed"] for b in branches} - set(map(str, SEEDS))
    if bad:
        raise ValueError(f"Seed tiếp diễn ngoài 4801-4810: {sorted(bad)}")
    return states, branches, features


def known_hashes(folders):
    out = {}
    for folder in map(Path, folders):
        for path in sorted(folder.rglob("states.csv")):
            for s in read(path):
                # Bỏ qua chính tập giữ riêng 2, để có thể truyền cả thư mục results/.
                if s.get("obs_hash") and s.get("status", "ok") == "ok" and s.get("split") != SPLIT:
                    out.setdefault(s["obs_hash"], f"{path.parent.as_posix()}:{s['state_id']}")
    return out


def export(folders, out, folder=DIR):
    """states.csv (bỏ kết quả lượt đối chứng) và features.npz cho Linh. Không đọc branches.csv."""
    states, _, features = read_folders(folders)
    ok = [s for k, s in sorted(states.items()) if s["status"] == "ok"]
    missing = [s["state_id"] for s in ok if s["state_id"] not in features]
    if missing:
        raise ValueError(f"Thiếu đặc trưng: {missing}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "states.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EXPORT_FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(ok)
    names = [s["state_id"] for s in ok]
    np.savez_compressed(out / "features.npz", state_id=np.array(names), features=np.stack([features[k] for k in names]))
    counts = {n: sum(s["checkpoint"] == n for s in ok) for n in ORDER}
    manifest = dict(states=len(ok), by_checkpoint=counts, encoder_sha256=load_plan(folder).get("encoder_sha256", ""),
                    states_sha256=digest(out / "states.csv"), features_sha256=digest(out / "features.npz"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


# ---- khóa dự đoán ----------------------------------------------------------------------------------

def read_predictions(path):
    models = defaultdict(dict)
    for row in read(Path(path)):
        if row["split"] != SPLIT:
            raise ValueError(f"split phải là {SPLIT}, gặp {row['split']}")
        score = float(row["score"])
        if not np.isfinite(score):
            raise ValueError(f"Điểm không hữu hạn: {row}")
        if row["state_id"] in models[row["model"]]:
            raise ValueError(f"Trùng dự đoán {row['model']} {row['state_id']}")
        models[row["model"]][row["state_id"]] = score
    missing = [m for m in REQUIRED if m not in models]
    if missing:
        raise ValueError(f"Thiếu mô hình {missing}")
    if set(models) & set(BASELINES):
        raise ValueError("Tên mô hình trùng đối chứng của Cúc")
    return dict(models)


def check_manifest(manifest, models):
    """Kiểm khai báo của Linh: dữ liệu train không chạm phần đã giữ riêng."""
    problems = []
    info = manifest.get("models", {})
    for name in models:
        entry = info.get(name)
        if entry is None:
            problems.append(f"{name}: manifest thiếu mô tả")
            continue
        used = list(entry.get("train_states", [])) + list(entry.get("selection_states", []))
        if not entry.get("train_states"):
            problems.append(f"{name}: thiếu train_states")
        for sid in used:
            parts = sid.split("-")
            seed = int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else None
            if parts[0] in PLAN["reserved"]["never_train_checkpoints"]:
                problems.append(f"{name}: dùng {sid} của checkpoint giữ riêng")
            elif seed is not None and 54000 <= seed <= 54999:
                problems.append(f"{name}: dùng {sid} trong dải seed giữ riêng")
            elif seed is not None and 70000 <= seed <= 70999:
                problems.append(f"{name}: dùng {sid} của test Wave 1")
        if not entry.get("sha256"):
            problems.append(f"{name}: thiếu SHA-256 tệp mô hình")
    cu = set(info.get("mlp_cu", {}).get("train_states", []))
    new = set(info.get("mlp_cu_moi", {}).get("train_states", []))
    if cu and new and not cu <= new:
        problems.append(f"mlp_cu_moi thiếu {len(cu - new)} trạng thái train của mlp_cu")
    return problems


def lock_predictions(predictions, manifest, folder=DIR, expected=None):
    folder = Path(folder)
    path = folder / "predictions_lock.json"
    if path.exists():
        raise FileExistsError(f"{path} đã khóa")
    models = read_predictions(predictions)
    info = json.loads(Path(manifest).read_text(encoding="utf-8"))
    problems = check_manifest(info, models)
    if expected is not None:
        for name, scores in models.items():
            if set(scores) != set(expected):
                problems.append(f"{name}: dự đoán {len(set(scores) & set(expected))}/{len(expected)} trạng thái đã export")
    if problems:
        raise ValueError("Chưa khóa được:\n" + "\n".join(problems))
    data = dict(locked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                predictions_sha256=digest(predictions), manifest_sha256=digest(manifest),
                models={n: dict(states=len(s), sha256=info["models"][n]["sha256"],
                                train_states=len(info["models"][n]["train_states"]),
                                train_checkpoints=sorted({k.split("-")[0] for k in info["models"][n]["train_states"]}))
                        for n, s in models.items()})
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return data


# ---- chấm ------------------------------------------------------------------------------------------

def average_precision(label, score):
    """Như evaluate_predictions.average_precision nhưng vector hóa để bootstrap nhanh."""
    label, score = np.asarray(label, float), np.asarray(score, float)
    positives = label.sum()
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    hits, ordered = np.cumsum(label[order]), score[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    return float(np.diff(np.r_[0, hits[ends]]) / positives @ (hits[ends] / (ends + 1)))


def draws(checkpoints, episodes_, n, seed):
    """Mỗi lần bootstrap: với từng checkpoint, rút lại lượt gốc có hoàn lại. Trả list {checkpoint: chỉ số hàng}."""
    strata = defaultdict(lambda: defaultdict(list))
    for i, (ck, ep) in enumerate(zip(checkpoints, episodes_)):
        strata[ck][ep].append(i)
    strata = {ck: [np.array(v) for _, v in sorted(eps.items())] for ck, eps in sorted(strata.items())}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({ck: np.concatenate([eps[j] for j in rng.integers(0, len(eps), len(eps))])
                    for ck, eps in strata.items()})
    return out


def interval(values):
    values = np.asarray(values, float)
    good = values[np.isfinite(values)]
    if not len(good):
        return float("nan"), float("nan"), 1.0
    low, high = np.percentile(good, [2.5, 97.5])
    return float(low), float(high), float(1 - len(good) / len(values))


def verdict(low, high, conclusive):
    if not conclusive:
        return "thiếu dữ liệu"
    if low > 0:
        return "tăng"
    if high < 0:
        return "giảm"
    return "chưa phân biệt được"


def contrast_pairs(models):
    extra = sorted(m for m in models if m not in REQUIRED and m not in BASELINES)
    return [("mlp_cu_moi", "mlp_cu"), ("mlp_cu", "entropy thấp"), ("mlp_cu_moi", "entropy thấp"),
            *[(m, "entropy thấp") for m in extra]]


def score_table(truth, models, threshold, n_boot=10_000, seed=0, rules=PLAN["conclusive"]):
    """truth: list dict(state_id, checkpoint, episode, D, D_cv, H). models: {tên: {state_id: điểm}}."""
    ids = [t["state_id"] for t in truth]
    for name, scores in models.items():
        missing = set(ids) - set(scores)
        if missing:
            raise ValueError(f"{name} thiếu {len(missing)} trạng thái, ví dụ {sorted(missing)[:3]}")
    models = {"entropy thấp": {t["state_id"]: -float(t["H"]) for t in truth},
              "entropy cao": {t["state_id"]: float(t["H"]) for t in truth}, **models}
    score = {m: np.array([models[m][k] for k in ids]) for m in models}
    labels = {kind: np.array([is_important(t[kind], threshold) for t in truth], float) for kind in ("D", "D_cv")}
    cks = [t["checkpoint"] for t in truth]
    reps = draws(cks, [t["episode"] for t in truth], n_boot, seed)
    group_cks = {"tất cả": sorted(set(cks)), **{g: [c for c in v if c in cks] for g, v in GROUPS.items()}}
    scores, contrasts = [], []
    for group, members in group_cks.items():
        rows = np.array([c in members for c in cks])
        if not rows.any():
            continue
        boot_idx = [np.concatenate([r[c] for c in members if c in r]) for r in reps]
        episodes_n = len({t["episode"] for t, keep in zip(truth, rows) if keep})
        for kind, y in labels.items():
            pos = int(y[rows].sum())
            neg = int(rows.sum()) - pos
            rate = [y[i].mean() for i in boot_idx]
            base = dict(group=group, label=kind, states=int(rows.sum()), episodes=episodes_n, positive=pos)
            ap = {m: np.array([average_precision(y[i], score[m][i]) for i in boot_idx]) for m in score}
            point = {m: average_precision(y[rows], score[m][rows]) for m in score}
            undefined = interval(ap["entropy thấp"])[2]
            conclusive = (pos >= rules["min_positive"] and neg >= rules["min_negative"]
                          and episodes_n >= rules["min_episodes"] and undefined <= rules["max_undefined_share"])
            low, high, _ = interval(rate)
            scores.append(dict(base, model="tỷ lệ dương", value=pos / len(y[rows]), low=low, high=high,
                               undefined_share=0.0, conclusive=int(conclusive)))
            for m in score:
                low, high, share = interval(ap[m])
                scores.append(dict(base, model=m, value=point[m], low=low, high=high, undefined_share=share,
                                   conclusive=int(conclusive)))
            for a, b in contrast_pairs(models):
                low, high, share = interval(ap[a] - ap[b])
                contrasts.append(dict(base, contrast=f"{a} - {b}", delta=point[a] - point[b], low=low, high=high,
                                      undefined_share=share, primary=int(group == "tất cả" and kind == "D" and
                                                                         (a, b) == ("mlp_cu_moi", "mlp_cu")),
                                      verdict=verdict(low, high, conclusive)))
    return scores, contrasts


def label_states(folders, known, min_sets):
    states, branches, _ = read_folders(folders)
    excluded = [dict(state_id=k, checkpoint=s["checkpoint"], reason=s["status"])
                for k, s in sorted(states.items()) if s["status"] != "ok"]
    ok = {k: s for k, s in states.items() if s["status"] == "ok"}
    for k, s in sorted(ok.items()):
        if s["obs_hash"] in known:
            excluded.append(dict(state_id=k, checkpoint=s["checkpoint"], reason=f"cùng ảnh với {known[s['obs_hash']]}"))
    ok = {k: s for k, s in ok.items() if s["obs_hash"] not in known}
    clean, rejected = validate([b for b in branches if b["state_id"] in ok], ok.values())
    rows = []
    for k, s in sorted(ok.items()):
        sets = {seed: v for seed, v in clean.get(k, {}).items() if seed in SEEDS}
        if len(sets) >= min_sets:
            rows.append(state_metrics(dict(s, split=SPLIT), sets))
        else:
            excluded.append(dict(state_id=k, checkpoint=s["checkpoint"], reason=f"mới có {len(sets)}/{min_sets} bộ đủ bảy hành động"))
    return rows, excluded, rejected


def checkpoint_counts(rows, excluded, threshold):
    out = []
    for name in ORDER:
        mine = [r for r in rows if r["checkpoint"] == name]
        out.append(dict(checkpoint=name, group=next(g for g, v in GROUPS.items() if name in v),
                        planned_episodes=PER_CHECKPOINT, planned_states=2 * PER_CHECKPOINT,
                        scored_episodes=len({r["episode"] for r in mine}), scored_states=len(mine),
                        positive_D=sum(is_important(r["D"], threshold) for r in mine),
                        positive_D_cv=sum(is_important(r["D_cv"], threshold) for r in mine),
                        excluded=sum(e["checkpoint"] == name for e in excluded)))
    return out


def fmt(v, digits=3):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{digits}f}".replace(".", ",")


def report(scores, contrasts, counts, lock_info):
    lines = ["# Tập giữ riêng 2 · Kết quả chấm độc lập", "",
             f"Chấm một lần lúc {datetime.now().astimezone().isoformat(timespec='minutes')}, sau khi khóa dự đoán "
             f"(`predictions.csv` SHA-256 `{lock_info['predictions_sha256'][:12]}…`, khóa lúc {lock_info['locked_at']}). "
             "Giao thức: [PROTOCOL.md](PROTOCOL.md). Khoảng 95% bootstrap theo lượt gốc, phân tầng theo checkpoint.", "",
             "## Số mẫu theo checkpoint", "",
             "| Checkpoint | Nhóm | Lượt chấm / dự kiến | Trạng thái chấm / dự kiến | Dương theo D | Dương theo D_cv | Bị loại |",
             "|---|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {c['checkpoint']} | {c['group']} | {c['scored_episodes']}/{c['planned_episodes']} | "
              f"{c['scored_states']}/{c['planned_states']} | {c['positive_D']} | {c['positive_D_cv']} | {c['excluded']} |"
              for c in counts]
    for kind, title in (("D", "Nhãn chính D ≥ 0,5"), ("D_cv", "Nhãn phụ D_cv ≥ 0,5")):
        mine = [s for s in scores if s["label"] == kind]
        models = list(dict.fromkeys(s["model"] for s in mine))
        lines += ["", f"## PR-AUC · {title}", "",
                  "| Nhóm | Trạng thái / lượt | Dương | " + " | ".join(models) + " |",
                  "|---|---:|---:|" + "---:|" * len(models)]
        for group in dict.fromkeys(s["group"] for s in mine):
            cells = {s["model"]: s for s in mine if s["group"] == group}
            first = next(iter(cells.values()))
            note = "" if first["conclusive"] else " (thiếu dữ liệu)"
            lines.append(f"| {group}{note} | {first['states']}/{first['episodes']} | {first['positive']} | " + " | ".join(
                f"{fmt(cells[m]['value'])} [{fmt(cells[m]['low'])}–{fmt(cells[m]['high'])}]" for m in models) + " |")
        lines += ["", "| Nhóm | Hiệu PR-AUC | Hiệu | Khoảng 95% | Bỏ mẫu bootstrap | Kết luận |", "|---|---|---:|---|---:|---|"]
        for c in (c for c in contrasts if c["label"] == kind):
            star = " **(chính)**" if c["primary"] else ""
            lines.append(f"| {c['group']} | {c['contrast']}{star} | {fmt(c['delta'])} | {fmt(c['low'])} đến {fmt(c['high'])} | "
                         f"{c['undefined_share']:.1%} | {c['verdict']} |")
    primary = next(c for c in contrasts if c["primary"])
    lines += ["", "## Kết luận chính", "",
              f"Thêm dữ liệu A11/A33: PR-AUC đổi {fmt(primary['delta'])} "
              f"(95%: {fmt(primary['low'])} đến {fmt(primary['high'])}) → **{primary['verdict']}**.", "",
              "## Mô hình đã khóa", "", "| Mô hình | Trạng thái train | Checkpoint train | SHA-256 |", "|---|---:|---|---|"]
    lines += [f"| {n} | {m['train_states']} | {', '.join(m['train_checkpoints'])} | `{m['sha256'][:12]}…` |"
              for n, m in lock_info["models"].items()]
    lines += ["", "Nhóm có ít hơn 5 trạng thái mỗi lớp hoặc ít hơn 10 lượt gốc ghi 'thiếu dữ liệu' và không kết luận. "
              "Nhãn từng trạng thái giữ trong thư mục riêng, không đưa lên Git."]
    return "\n".join(lines) + "\n"


def score(folders, known_folders, predictions, manifest, private, folder=DIR, n_boot=10_000):
    folder, private = Path(folder), Path(private)
    data = load_plan(folder)
    opened = folder / "opened.json"
    if opened.exists():
        raise FileExistsError("Tập giữ riêng 2 đã mở một lần")
    lock_path = folder / "predictions_lock.json"
    if not lock_path.exists():
        raise FileNotFoundError("Chưa khóa dự đoán. Chạy lock-predictions và commit predictions_lock.json trước.")
    lock_info = json.loads(lock_path.read_text(encoding="utf-8"))
    if digest(predictions) != lock_info["predictions_sha256"] or digest(manifest) != lock_info["manifest_sha256"]:
        raise ValueError("predictions.csv hoặc manifest.json khác bản đã khóa")
    models = read_predictions(predictions)
    problems = check_manifest(json.loads(Path(manifest).read_text(encoding="utf-8")), models)
    if problems:
        raise ValueError("\n".join(problems))
    threshold = float(data["label"]["primary"].split(">=")[1])
    rows, excluded, rejected = label_states(folders, known_hashes(known_folders), data["min_sets"])
    private.mkdir(parents=True, exist_ok=True)
    # Ghi dấu đã mở trước khi tính, để lỗi giữa chừng không thành lượt mở thứ hai âm thầm.
    opened.write_text(json.dumps(dict(opened_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                                      states=len(rows), predictions_sha256=lock_info["predictions_sha256"])) + "\n")
    scores, contrasts = score_table(rows, models, threshold, n_boot)
    counts = checkpoint_counts(rows, excluded, threshold)
    write(private / "metrics.csv", rows)
    write(private / "excluded.csv", excluded)
    write(private / "rejected.csv", rejected)
    write(folder / "scores.csv", scores)
    write(folder / "contrasts.csv", contrasts)
    write(folder / "counts.csv", counts)
    (folder / "RESULTS.md").write_text(report(scores, contrasts, counts, lock_info), encoding="utf-8", newline="\n")
    return scores, contrasts, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lock")
    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", choices=ORDER)
    c.add_argument("--out", type=Path)
    c.add_argument("--workers", type=int, default=6)
    e = sub.add_parser("export")
    e.add_argument("--data", type=Path, nargs="+", required=True)
    e.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("lock-predictions")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--exported", type=Path, required=True, help="states.csv đã giao Linh")
    s = sub.add_parser("score")
    s.add_argument("--data", type=Path, nargs="+", required=True)
    s.add_argument("--known", type=Path, nargs="*", default=[], help="thư mục có states.csv của mọi dữ liệu khác")
    s.add_argument("--predictions", type=Path, required=True)
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--private", type=Path, default=PRIVATE / "score")
    args = parser.parse_args()
    if args.command == "lock":
        print("Đã khóa", lock())
    elif args.command == "collect":
        out = args.out or PRIVATE / (args.checkpoint or "all")
        print(len(collect(args.checkpoint, out, args.workers)), "mốc dự kiến, ghi vào", out)
    elif args.command == "export":
        print(json.dumps(export(args.data, args.out), indent=1, ensure_ascii=False))
    elif args.command == "lock-predictions":
        expected = [r["state_id"] for r in read(args.exported)]
        print(json.dumps(lock_predictions(args.predictions, args.manifest, expected=expected), indent=1, ensure_ascii=False))
    else:
        _, contrasts, _ = score(args.data, args.known, args.predictions, args.manifest, args.private)
        print((DIR / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
