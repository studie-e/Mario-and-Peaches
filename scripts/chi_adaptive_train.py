"""Chạy PPO thích nghi của Chi mà không sửa ``mario_ppo/train.py`` hay ``ppo.py``.

Mọi cải tiến nằm trong ``mario_ppo/ppo_adaptive.py``. Script này chỉ thay hàm
``ppo_update`` bằng một wrapper tạm thời khi bật ``adaptive.enabled=true``; khi
tắt hoặc khi mọi hệ số bằng mặc định gốc, nó gọi đúng ``ppo_update`` gốc và không
thêm khóa vào cấu hình huấn luyện.

Ví dụ (đối chứng PPO gốc, không đổi gì):

    python -m scripts.chi_adaptive_train --config configs/default.yaml \\
        run_dir=runs/chi/adaptive-off adaptive.enabled=false

Ví dụ bật β(s) học từ bộ dự đoán V2 đã đóng băng và loss phụ từ nhánh thật của
Wave 1 (chỉ split train; cần tệp đặc trưng hoặc ảnh của trạng thái):

    python -m scripts.chi_adaptive_train --config results/ppo-team-20261220/configs/4-2-B-s11.yaml \\
        adaptive.enabled=true adaptive.beta_mode=learned \\
        adaptive.predictor_manifest=results/ppo-adaptive/chi-verify-20261222/linh-v2-manifest.json \\
        adaptive.aux_coef=0.1 \\
        adaptive.aux_states=results/ppo-adaptive/hien-v2/wave1/train/states.csv \\
        adaptive.aux_branches=results/ppo-adaptive/hien-v2/wave1/train/branches.csv \\
        adaptive.aux_features_npz=results/ppo-adaptive/hien-v2/wave1/train/features.npz

Ví dụ bật β cố định 0,03 và loss phụ:

    python -m scripts.chi_adaptive_train --config results/ppo-team-20261220/configs/4-2-B-s11.yaml \\
        adaptive.enabled=true adaptive.beta_mode=fixed adaptive.beta_value=0.03 \\
        adaptive.aux_coef=0.1 adaptive.aux_states=results/ppo-adaptive/hien-v2/wave1/train/states.csv \\
        adaptive.aux_branches=results/ppo-adaptive/hien-v2/wave1/train/branches.csv \\
        adaptive.aux_features_npz=results/ppo-adaptive/hien-v2/wave1/train/features.npz

Các chế độ β: ``off``, ``fixed``, ``mean`` (truyền β trung bình tập train qua
``beta_value``), ``shuffled`` (xáo u một lần trên toàn rollout, giữ β theo mẫu qua các epoch)
và ``learned`` (nạp manifest dự đoán đã đóng băng qua ``scripts.chi_predictor_loader``).

Loss phụ nhận ``obs`` uint8 (nếu có ``aux_obs_npz``) hoặc ``features`` 512 chiều
của bộ mã hóa chung đã đóng băng (``aux_features_npz``). Theo V2, loss phụ chỉ
dùng split ``train`` với tối thiểu 5 bộ mỗi trạng thái và nhãn chính ``D``;
``D_cv`` chỉ là chỉ báo phụ. Không dùng dữ liệu test/validation/pilot hay
checkpoint B22/B33 cho loss phụ.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from mario_ppo.ppo_adaptive import (
    aux_batch_from_targets,
    branch_aux_targets,
    constant_beta_fn,
    shuffled_beta_fn,
)
from scripts.chi_predictor_loader import load_frozen_predictor, sha256_file

DEFAULTS = {
    "enabled": False,
    "beta_mode": "off",
    "beta_value": 0.01,
    "beta_min": 0.003,
    "beta_max": 0.03,
    "beta_shuffle_seed": 0,
    "predictor_manifest": None,
    "aux_coef": 0.0,
    "aux_states": None,
    "aux_branches": None,
    "aux_input": "auto",
    "aux_obs_npz": None,
    "aux_features_npz": None,
    "aux_feature_dim": 512,
    "aux_splits": ["train"],
    "aux_exclude_checkpoints": ["B22", "B33"],
    "aux_min_sets": 5,
    "aux_prior_strength": 2.0,
    "aux_weight_metric": "D",
    "aux_batch_size": 0,
    "aux_seed": 0,
}
BETA_MODES = ("off", "fixed", "mean", "shuffled", "learned")
AUX_SPLITS = ("train",)
AUX_INPUTS = ("auto", "obs", "features")
PROTECTED_CHECKPOINTS = ("B22", "B33")
V2_MIN_TRAIN_SETS = 5


def prepare_config(cfg):
    """Trả bản ``adaptive`` đã điền mặc định và kiểm tra ràng buộc; không sửa ``cfg``."""
    defaults = OmegaConf.create(DEFAULTS)
    current = cfg.get("adaptive")
    if current is None:
        current = OmegaConf.create({})
    adaptive = OmegaConf.merge(defaults, current)
    mode = str(adaptive.beta_mode)
    if mode not in BETA_MODES:
        raise ValueError(f"beta_mode phải thuộc {BETA_MODES}")
    beta_min, beta_max = float(adaptive.beta_min), float(adaptive.beta_max)
    if not (np.isfinite(beta_min) and np.isfinite(beta_max)) or beta_min < 0 or beta_max < beta_min:
        raise ValueError("cần 0 <= beta_min <= beta_max hữu hạn")
    if mode in ("fixed", "mean"):
        value = float(adaptive.beta_value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("beta_value phải hữu hạn và không âm")
    if adaptive.enabled and mode in ("shuffled", "learned") and not adaptive.predictor_manifest:
        raise ValueError("beta_mode shuffled/learned cần adaptive.predictor_manifest")
    coef = float(adaptive.aux_coef)
    if not np.isfinite(coef) or coef < 0:
        raise ValueError("aux_coef phải hữu hạn và không âm")
    if str(adaptive.aux_weight_metric) not in ("D", "D_cv"):
        raise ValueError("aux_weight_metric phải là 'D' hoặc 'D_cv'")
    if adaptive.enabled and coef > 0:
        missing = [key for key in ("aux_states", "aux_branches") if not adaptive[key]]
        if missing:
            raise ValueError(f"bật loss phụ cần {missing}")
        if not adaptive.aux_obs_npz and not adaptive.aux_features_npz:
            raise ValueError("bật loss phụ cần adaptive.aux_obs_npz hoặc adaptive.aux_features_npz")
        aux_input = str(adaptive.aux_input)
        if aux_input not in AUX_INPUTS:
            raise ValueError(f"aux_input phải thuộc {AUX_INPUTS}")
        if aux_input == "obs" and not adaptive.aux_obs_npz:
            raise ValueError("aux_input='obs' cần adaptive.aux_obs_npz")
        if aux_input == "features" and not adaptive.aux_features_npz:
            raise ValueError("aux_input='features' cần adaptive.aux_features_npz")
        if int(adaptive.aux_feature_dim) <= 0:
            raise ValueError("aux_feature_dim phải dương")
        splits = list(map(str, adaptive.aux_splits))
        if not splits:
            raise ValueError("loss phụ cần ít nhất một split train")
        bad_splits = set(splits) - set(AUX_SPLITS)
        if bad_splits:
            raise ValueError(f"loss phụ chỉ dùng split train, không dùng {sorted(bad_splits)}")
        if int(adaptive.aux_min_sets) < V2_MIN_TRAIN_SETS:
            raise ValueError(
                f"V2 yêu cầu aux_min_sets >= {V2_MIN_TRAIN_SETS} cho split train")
        excluded = set(map(str, adaptive.aux_exclude_checkpoints))
        for name in PROTECTED_CHECKPOINTS:
            if name not in excluded:
                raise ValueError(f"checkpoint {name} là holdout/kiểm tra ngoài, "
                                 "không được dùng cho loss phụ")
    return adaptive


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _load_aux_obs(path, state_ids, obs_shape):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "state_id" in data and "obs" in data:
            ids = [str(value) for value in data["state_id"].tolist()]
            obs = np.asarray(data["obs"])
            if len(ids) != obs.shape[0]:
                raise ValueError("state_id và obs không cùng số hàng")
            mapping = dict(zip(ids, obs))
        else:
            mapping = {str(key): np.asarray(data[key]) for key in data.files}
    missing = [sid for sid in state_ids if sid not in mapping]
    if missing:
        raise ValueError(f"obs npz thiếu {len(missing)} trạng thái, ví dụ {missing[:3]}")
    selected = {sid: mapping[sid] for sid in state_ids}
    for sid, array in selected.items():
        if array.dtype != np.uint8:
            raise ValueError(f"obs của {sid} phải uint8, nhận {array.dtype}")
        if obs_shape is not None and tuple(array.shape) != tuple(obs_shape):
            raise ValueError(f"obs của {sid} có shape {array.shape}, cần {tuple(obs_shape)}")
    return selected


def _load_aux_features(path, state_ids, feature_dim):
    path = Path(path)
    feature_dim = int(feature_dim)
    with np.load(path, allow_pickle=False) as data:
        if "state_id" in data and "features" in data:
            ids = [str(value) for value in data["state_id"].tolist()]
            features = np.asarray(data["features"])
            if len(ids) != features.shape[0]:
                raise ValueError("state_id và features không cùng số hàng")
            mapping = dict(zip(ids, features))
        else:
            mapping = {str(key): np.asarray(data[key]) for key in data.files}
    missing = [sid for sid in state_ids if sid not in mapping]
    if missing:
        raise ValueError(f"features npz thiếu {len(missing)} trạng thái, ví dụ {missing[:3]}")
    selected = {}
    for sid in state_ids:
        array = np.asarray(mapping[sid])
        if array.size == feature_dim:
            array = array.reshape(feature_dim)
        if array.shape != (feature_dim,):
            raise ValueError(f"features của {sid} có shape {array.shape}, cần ({feature_dim},)")
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"features của {sid} phải là số thực, nhận {array.dtype}")
        array = np.asarray(array, dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError(f"features của {sid} có giá trị không hữu hạn")
        selected[sid] = array
    return selected


def build_aux_batch(cfg, adaptive):
    """Dựng ``aux_batch`` từ CSV nhánh thật và tệp đặc trưng/obs; trả kèm tóm tắt."""
    states = _read_csv(adaptive.aux_states)
    branches = _read_csv(adaptive.aux_branches)
    splits = set(map(str, adaptive.aux_splits))
    excluded = set(map(str, adaptive.aux_exclude_checkpoints))
    keep = {row["state_id"] for row in states
            if row.get("split") in splits and row.get("checkpoint") not in excluded}
    states = [row for row in states if row["state_id"] in keep]
    branches = [row for row in branches if row["state_id"] in keep]
    targets = branch_aux_targets(
        states, branches, min_sets=int(adaptive.aux_min_sets),
        prior_strength=float(adaptive.aux_prior_strength),
        weight_metric=str(adaptive.aux_weight_metric))
    if not targets["state_ids"]:
        raise ValueError(f"không có trạng thái loss phụ hợp lệ: {targets['skipped']}")
    aux_input = str(adaptive.aux_input)
    use_obs = aux_input == "obs" or (aux_input == "auto" and bool(adaptive.aux_obs_npz))
    if use_obs:
        obs_shape = (int(cfg.env.frame_stack), int(cfg.env.size), int(cfg.env.size))
        arrays = _load_aux_obs(adaptive.aux_obs_npz, targets["state_ids"], obs_shape)
        kind, source_path = "obs", adaptive.aux_obs_npz
    else:
        arrays = _load_aux_features(adaptive.aux_features_npz, targets["state_ids"],
                                    int(adaptive.aux_feature_dim))
        kind, source_path = "features", adaptive.aux_features_npz
    batch = aux_batch_from_targets(targets, arrays, kind=kind)
    summary = {
        "input_kind": kind,
        "input_path": Path(source_path).as_posix(),
        "input_sha256": sha256_file(source_path),
        "splits": sorted(splits),
        "exclude_checkpoints": sorted(excluded),
        "weight_metric": str(adaptive.aux_weight_metric),
        "primary_label": "D >= 0.5",
        "min_sets": int(adaptive.aux_min_sets),
        "prior_strength": float(adaptive.aux_prior_strength),
        "states_available": len(states),
        "branches_available": len(branches),
        "states_used": len(targets["state_ids"]),
        "state_ids": targets["state_ids"],
        "skipped": targets["skipped"],
        "sets": targets["sets"].tolist(),
        "D": targets["D"].tolist(),
        "D_cv": targets["D_cv"].tolist(),
        "weights": targets["weights"].tolist(),
        "branches_sha256": sha256_file(adaptive.aux_branches),
        "states_sha256": sha256_file(adaptive.aux_states),
    }
    if adaptive.aux_obs_npz:
        summary["obs_npz_sha256"] = sha256_file(adaptive.aux_obs_npz)
    if adaptive.aux_features_npz:
        summary["features_npz_sha256"] = sha256_file(adaptive.aux_features_npz)
    return batch, summary


def build_beta(adaptive, *, train_seed=0):
    """Trả ``(beta_fn, u_predictor, metadata)`` theo ``adaptive.beta_mode``."""
    mode = str(adaptive.beta_mode)
    if mode == "off":
        return None, None, {"beta_mode": "off"}
    if mode in ("fixed", "mean"):
        value = float(adaptive.beta_value)
        return constant_beta_fn(value), None, {"beta_mode": mode, "beta_value": value}
    predictor = load_frozen_predictor(adaptive.predictor_manifest)
    meta = {"beta_mode": mode, "predictor": predictor.metadata}
    if mode == "learned":
        return None, predictor, meta
    seed_base = 100_000 * int(train_seed) + int(adaptive.beta_shuffle_seed)
    beta_fn = shuffled_beta_fn(predictor, beta_min=float(adaptive.beta_min),
                               beta_max=float(adaptive.beta_max), seed=seed_base)
    meta.update({
        "shuffle_scope": "rollout",
        "shuffle_seed_base": seed_base,
        "shuffle_seed_formula": "100000 * train_seed + beta_shuffle_seed + rollout_index",
        "rollout_index_starts_at": 1,
        "beta_attached_across_minibatches_and_epochs": True,
    })
    return beta_fn, None, meta


def build_context(cfg):
    """Chuẩn bị toàn bộ ngữ cảnh cập nhật trước khi huấn luyện."""
    adaptive = prepare_config(cfg)
    adaptive_dict = OmegaConf.to_container(adaptive, resolve=True)
    if not adaptive.enabled:
        return {"enabled": False, "adaptive": adaptive_dict}
    beta_fn, u_predictor, beta_meta = build_beta(adaptive, train_seed=int(cfg.get("seed", 0)))
    aux_batch = aux_summary = None
    if float(adaptive.aux_coef) > 0:
        aux_batch, aux_summary = build_aux_batch(cfg, adaptive)
    return {
        "enabled": True,
        "adaptive": adaptive_dict,
        "beta_fn": beta_fn,
        "u_predictor": u_predictor,
        "beta_meta": beta_meta,
        "aux_batch": aux_batch,
        "aux_summary": aux_summary,
    }


def make_update(original_update, context, cfg):
    """Tạo wrapper tương thích chữ ký ``ppo_update``; tắt thì trả bản gốc."""
    if not context["enabled"]:
        return original_update
    adaptive = context["adaptive"]
    if str(adaptive["beta_mode"]) == "off" and float(adaptive["aux_coef"]) == 0:
        return original_update

    from mario_ppo.ppo_adaptive import adaptive_ppo_update

    def update(model, optimizer, batch, algo_cfg):
        return adaptive_ppo_update(
            model, optimizer, batch, algo_cfg,
            beta_fn=context["beta_fn"], u_predictor=context["u_predictor"],
            beta_min=float(adaptive["beta_min"]), beta_max=float(adaptive["beta_max"]),
            aux_batch=context["aux_batch"],
            aux_coef=float(adaptive["aux_coef"]),
            aux_batch_size=int(adaptive["aux_batch_size"]),
            aux_seed=int(adaptive["aux_seed"]))

    return update


def _protocol(context, cfg, run_dir):
    adaptive = context["adaptive"]
    data = {
        "adaptive": adaptive,
        "beta": context.get("beta_meta"),
        "aux": context.get("aux_summary"),
        "algo": {
            **{key: cfg.algo.get(key) for key in ("ent_coef", "lr", "update_epochs",
                                                   "num_minibatches")},
            "aux_coef": adaptive.get("aux_coef"),
            "aux_batch_size": adaptive.get("aux_batch_size"),
            "aux_seed": adaptive.get("aux_seed"),
        },
        "ppo_adaptive_sha256": sha256_file(Path(__file__).resolve().parents[1]
                                           / "mario_ppo" / "ppo_adaptive.py"),
    }
    path = Path(run_dir) / "adaptive_protocol.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")
    return path


def run(cfg):
    from unittest.mock import patch

    import mario_ppo.ppo as ppo
    import mario_ppo.train as train_module

    context = build_context(cfg)
    update = make_update(ppo.ppo_update, context, cfg)
    if not context["enabled"] or update is ppo.ppo_update:
        return train_module.train(cfg)
    with patch.object(ppo, "ppo_update", update):
        run_dir = train_module.train(cfg)
    _protocol(context, cfg, run_dir)
    return run_dir


def load_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*", help="khóa=giá trị OmegaConf")
    args = parser.parse_args(argv)
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    return cfg, args.dry_run


def main(argv=None):
    cfg, dry = load_config(argv)
    if dry:
        context = build_context(cfg)
        printable = {"enabled": context["enabled"], "adaptive": context["adaptive"]}
        if context.get("beta_meta") is not None:
            printable["beta"] = context["beta_meta"]
        if context.get("aux_summary") is not None:
            printable["aux"] = context["aux_summary"]
        if context.get("aux_batch") is not None:
            batch = context["aux_batch"]
            key = "features" if "features" in batch else "obs"
            printable["aux_batch_shapes"] = {
                key: list(batch[key].shape),
                "target_probs": list(batch["target_probs"].shape),
                "weights": list(batch["weights"].shape),
            }
        print(json.dumps(printable, indent=2, ensure_ascii=False, default=str))
        return
    run_dir = run(cfg)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
