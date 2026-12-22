"""Nạp mô hình dự đoán u(s) đã đóng băng theo manifest có kiểm SHA-256.

Đây là giao diện phía Chi để nối đầu ra của Linh vào ``ppo_adaptive``. Có hai
định dạng manifest:

``chi-frozen-u-predictor-v1`` (plugin tự viết, chuẩn hóa ngoài)::

    {
      "format": "chi-frozen-u-predictor-v1",
      "encoder_checkpoint": "best_models/1-4/selected-20261204/checkpoint.pt",
      "encoder_sha256": "8bc52f...",
      "normalizer": "results/.../normalizer.npz",       # tùy chọn: mean, std
      "normalizer_sha256": "...",
      "plugin": "results/.../linh_predictor.py",
      "plugin_sha256": "...",
      "factory": "load_predictor",
      "factory_kwargs": {},
      "model": "results/.../model.pt",
      "model_sha256": "...",
      "feature_version": "...",
      "predictions": "results/.../predictions.csv",     # tùy chọn, chỉ ghi lại
      "predictions_sha256": "..."
    }

``chi-frozen-u-predictor-v2`` (artifact joblib của Linh, V2, chuẩn hóa nằm
trong pipeline sklearn)::

    {
      "format": "chi-frozen-u-predictor-v2",
      "encoder_checkpoint": "best_models/1-4/selected-20261204/checkpoint.pt",
      "encoder_sha256": "8bc52f...",
      "model": "results/.../frozen_predictor.joblib",
      "model_sha256": "15eec7...",
      "model_name": "mlp",
      "protocol_version": 2,
      "label": "D >= 0.5",
      "threshold_D": 0.5,
      "feature_dim": 512,
      "feature_version": "8bc52f...",                    # bằng encoder_sha256
      "predictions": "results/.../fit/predictions.csv",
      "predictions_sha256": "...",
      "blind_predictions": "results/.../blind-test/predictions.csv",
      "blind_predictions_sha256": "...",
      "fit_report": "results/.../fit/report.json",        # tùy chọn
      "fit_report_sha256": "...",
      "blind_manifest": "results/.../blind-test/manifest.json",   # tùy chọn
      "blind_manifest_sha256": "..."
    }

Với V1, ``factory(model_path, **factory_kwargs)`` trả về callable nhận tensor
đặc trưng đã chuẩn hóa ``(B, 512)`` và trả ``u`` trong [0, 1]. Với V2,
``predictor.predict_features(features)`` nhận **đặc trưng thô** 512 chiều từ bộ
mã hóa đóng băng (pipeline sklearn tự chuẩn hóa), còn ``predictor(obs)`` đi qua
``model.encoder`` của checkpoint rồi mới tới predictor. Mọi phép tính chạy trong
``torch.no_grad()``; bộ mã hóa đóng băng không nhận gradient. Với V2, checkpoint
bộ mã hóa được nạp lười ở lần gọi ``predictor(obs)`` đầu tiên để có thể kiểm
đường đặc trưng mà không cần môi trường mô phỏng.

    python -m scripts.chi_predictor_loader --manifest <manifest.json> --obs-npz <obs.npz>
    python -m scripts.chi_predictor_loader --manifest <manifest.json> --features-npz <features.npz>

Lệnh trên chỉ kiểm tra nạp mô hình và in thống kê u(s), không ghi kết quả thí
nghiệm. ``joblib``/``sklearn`` chỉ cần khi nạp manifest V2.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import torch

from mario_ppo.ppo_adaptive import beta_from_u, feature_u_predictor

FORMAT = "chi-frozen-u-predictor-v1"
FORMAT_V2 = "chi-frozen-u-predictor-v2"
FORMATS = (FORMAT, FORMAT_V2)
V2_LABEL = "D >= 0.5"
V2_THRESHOLD_D = 0.5
V2_PROTOCOL_VERSION = 2
V2_FEATURE_DIM = 512


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(base, value):
    path = Path(value)
    if path.is_absolute():
        return Path(os.path.normpath(str(path)))
    candidate = base / path
    resolved = candidate if candidate.exists() or not path.exists() else path
    return Path(os.path.normpath(str(resolved)))


def _verify(path, expected, label):
    if expected is None:
        raise ValueError(f"manifest thiếu sha256 cho {label}")
    got = sha256_file(path)
    if got.lower() != str(expected).lower():
        raise ValueError(f"Sai SHA-256 {label}: {got} != {expected}")
    return got


def load_normalizer(path):
    """Đọc mean/std từ ``.npz`` hoặc ``.json``; trả hai tensor float32 một chiều."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "mean" not in data or "std" not in data:
                raise ValueError(f"{path} cần có khóa mean và std")
            mean, std = data["mean"], data["std"]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "mean" not in data or "std" not in data:
            raise ValueError(f"{path} cần có khóa mean và std")
        mean, std = data["mean"], data["std"]
    mean = torch.as_tensor(np.asarray(mean, dtype=np.float32)).flatten()
    std = torch.as_tensor(np.asarray(std, dtype=np.float32)).flatten()
    if mean.ndim != 1 or mean.numel() == 0 or not torch.isfinite(mean).all():
        raise ValueError("mean phải là vector hữu hạn khác rỗng")
    if std.shape != mean.shape or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("std phải cùng shape mean, hữu hạn và dương")
    return mean, std


def _load_factory(plugin_path, factory_name, model_path, kwargs):
    name = f"_chi_predictor_{sha256_file(plugin_path)[:12]}"
    spec = importlib.util.spec_from_file_location(name, plugin_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không nạp được plugin {plugin_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        factory = getattr(module, factory_name)
    except AttributeError as exc:
        raise ValueError(f"Plugin {plugin_path} không có factory {factory_name}") from exc
    if not callable(factory):
        raise ValueError(f"{factory_name} không phải callable")
    predictor = factory(str(model_path), **dict(kwargs))
    if not callable(predictor):
        raise ValueError("factory phải trả về callable predictor(features) -> u")
    return predictor


class LoadedFrozenPredictor:
    """Callable ``obs -> u(s)`` kèm metadata kiểm tra của manifest.

    ``predict_features`` (chỉ có ở V2) nhận đặc trưng thô 512 chiều và trả ``u``.
    ``predict``/``__call__`` nhận ảnh uint8 và đi qua bộ mã hóa đóng băng.
    """

    def __init__(self, predict, metadata, *, predict_features=None):
        self.predict = predict
        self.metadata = metadata
        self.predict_features = predict_features

    def __call__(self, obs):
        return self.predict(obs)


# ---- joblib / sklearn artifact của Linh (V2) ------------------------------

def _load_joblib_compatible(path):
    """Nạp joblib, kể cả artifact NumPy 2.x khi chạy bằng NumPy 1.x.

    Artifact của Linh được tạo bằng scikit-learn 1.9 / NumPy 2.x. Với NumPy
    1.26, pickle của ``MT19937``/``RandomState`` trong MLPClassifier dùng định
    dạng trạng thái mới nên ``joblib.load`` thường lỗi ``ValueError``. Hàm này
    thử đường chuẩn trước; nếu lỗi thì dùng unpickler tương thích chỉ trong
    lúc nạp, không sửa module numpy toàn cục. Trạng thái RNG không được dùng
    khi suy luận, nên chỉ cần dựng lại đúng đối tượng model/bộ chuẩn hóa.
    """
    import joblib

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        try:
            return joblib.load(path)
        except (ValueError, AttributeError, TypeError, ImportError) as first_error:
            try:
                return _load_joblib_compat_unpickler(Path(path))
            except Exception as second_error:
                raise RuntimeError(
                    f"Không nạp được artifact joblib {path}: {first_error}; "
                    f"thử unpickler tương thích cũng lỗi: {second_error}"
                ) from second_error


def _load_joblib_compat_unpickler(path):
    import joblib.numpy_pickle as npk

    import numpy.random._pickle as np_pickle

    original_bg_ctor = getattr(np_pickle, "__bit_generator_ctor")
    original_rs_ctor = getattr(np_pickle, "__randomstate_ctor")

    def compat_bg_ctor(bit_generator_name="MT19937", bit_generator_ctor=None):
        if isinstance(bit_generator_name, type) and issubclass(
                bit_generator_name, np.random.BitGenerator):
            return bit_generator_name()
        if isinstance(bit_generator_name, np.random.BitGenerator):
            return bit_generator_name
        if bit_generator_ctor is None:
            return original_bg_ctor(bit_generator_name)
        return original_bg_ctor(bit_generator_name, bit_generator_ctor)

    def compat_rs_ctor(bit_generator_name="MT19937", bit_generator_ctor=None):
        if isinstance(bit_generator_name, np.random.BitGenerator):
            return np.random.RandomState(bit_generator_name)
        if bit_generator_ctor is None:
            return original_rs_ctor(bit_generator_name)
        return original_rs_ctor(bit_generator_name, bit_generator_ctor)

    class _CompatUnpickler(npk.NumpyUnpickler):
        def find_class(self, module, name):
            if module == "numpy.random._pickle":
                if name == "__bit_generator_ctor":
                    return compat_bg_ctor
                if name == "__randomstate_ctor":
                    return compat_rs_ctor
            return super().find_class(module, name)

        def load_build(self):
            # NumPy 2.x ghi trạng thái BitGenerator dưới dạng tuple (dict,).
            if len(self.stack) >= 2:
                inst, state = self.stack[-2], self.stack[-1]
                if (isinstance(inst, np.random.BitGenerator)
                        and isinstance(state, tuple) and state
                        and isinstance(state[0], dict)):
                    self.stack[-1] = state[0]
            return super().load_build()

    _CompatUnpickler.dispatch = npk.NumpyUnpickler.dispatch.copy()
    _CompatUnpickler.dispatch[pickle.BUILD[0]] = _CompatUnpickler.load_build

    with Path(path).open("rb") as stream:
        with npk._validate_fileobject_and_memmap(stream, str(path), None) as (fobj, mode):
            if isinstance(fobj, str):
                raise ValueError("artifact joblib quá cũ (trước 0.10) không hỗ trợ")
            unpickler = _CompatUnpickler(str(path), fobj, True, mmap_mode=mode)
            obj = unpickler.load()
            if unpickler.compat_mode:
                warnings.warn(
                    "Artifact joblib dùng định dạng cũ; nên lưu lại bằng joblib mới.",
                    DeprecationWarning, stacklevel=2)
            return obj


def _artifact_metadata(manifest, artifact, hashes, feature_version):
    if not isinstance(artifact, dict):
        raise ValueError("artifact V2 phải là dict có khóa model và metadata")
    required = ("model", "model_name", "feature_version", "protocol_version",
                "label", "threshold_D")
    missing = [key for key in required if key not in artifact]
    if missing:
        raise ValueError(f"artifact V2 thiếu khóa: {missing}")
    if artifact["protocol_version"] != V2_PROTOCOL_VERSION:
        raise ValueError(f"artifact V2 protocol_version phải là {V2_PROTOCOL_VERSION}")
    if artifact["label"] != V2_LABEL:
        raise ValueError(f"artifact V2 label phải là {V2_LABEL!r}")
    if abs(float(artifact["threshold_D"]) - V2_THRESHOLD_D) > 1e-12:
        raise ValueError(f"artifact V2 threshold_D phải là {V2_THRESHOLD_D}")
    if str(artifact["feature_version"]).lower() != feature_version.lower():
        raise ValueError("feature_version trong artifact không khớp manifest/encoder")
    for key in ("model_name", "protocol_version", "label", "threshold_D"):
        if manifest.get(key) is not None:
            left, right = manifest[key], artifact[key]
            if key == "threshold_D":
                same = abs(float(left) - float(right)) <= 1e-12
            elif key == "protocol_version":
                same = int(left) == int(right)
            else:
                same = str(left) == str(right)
            if not same:
                raise ValueError(f"{key} trong manifest không khớp artifact V2")
    model = artifact["model"]
    if not hasattr(model, "predict_proba") or not callable(model.predict_proba):
        raise ValueError("model V2 phải có predict_proba")
    return {
        "model_name": str(artifact["model_name"]),
        "protocol_version": int(artifact["protocol_version"]),
        "label": str(artifact["label"]),
        "threshold_D": float(artifact["threshold_D"]),
        "feature_version": str(artifact["feature_version"]),
    }


def _make_v2_predictor(model, feature_dim):
    feature_dim = int(feature_dim)
    if feature_dim <= 0:
        raise ValueError("feature_dim phải dương")
    model_dim = getattr(model, "n_features_in_", None)
    if model_dim is not None and int(model_dim) != feature_dim:
        raise ValueError(f"model V2 nhận {model_dim} đặc trưng, manifest ghi {feature_dim}")

    def predict_features(features):
        with torch.no_grad():
            if torch.is_tensor(features):
                array = features.detach().cpu().numpy()
            else:
                array = np.asarray(features)
            array = np.asarray(array, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != feature_dim:
                raise ValueError(
                    f"đặc trưng V2 phải có shape (N, {feature_dim}), nhận {tuple(array.shape)}")
            if array.shape[0] == 0:
                raise ValueError("batch đặc trưng V2 rỗng")
            if not np.isfinite(array).all():
                raise ValueError("đặc trưng V2 có giá trị không hữu hạn")
            proba = np.asarray(model.predict_proba(array))
            if proba.ndim != 2 or proba.shape[0] != array.shape[0] or proba.shape[1] < 2:
                raise ValueError(f"predict_proba trả shape không hợp lệ {proba.shape}")
            u = proba[:, 1].astype(np.float64)
            if not np.isfinite(u).all():
                raise ValueError("predict_proba có giá trị không hữu hạn")
            u = np.clip(u, 0.0, 1.0).astype(np.float32)
            return torch.as_tensor(u, dtype=torch.float32)

    return predict_features


def _load_v2(manifest_path, manifest, *, device="cpu"):
    base = manifest_path.parent
    required = ("encoder_checkpoint", "encoder_sha256", "model", "model_sha256",
                "feature_version")
    missing = [key for key in required if not manifest.get(key)]
    if missing:
        raise ValueError(f"manifest thiếu khóa: {missing}")

    encoder_path = _resolve(base, manifest["encoder_checkpoint"])
    # The submission stores the same encoder under checkpoints/. Keep the
    # locked manifest intact and verify the original SHA-256 below.
    root = Path(__file__).resolve().parents[1]
    if encoder_path.resolve() == root / "best_models/1-4/selected-20261204/checkpoint.pt" and not encoder_path.exists():
        encoder_path = root / "checkpoints/1-4.pt"
    model_path = _resolve(base, manifest["model"])
    hashes = {
        "manifest_sha256": sha256_file(manifest_path),
        "encoder_sha256": _verify(encoder_path, manifest["encoder_sha256"], "encoder"),
        "model_sha256": _verify(model_path, manifest["model_sha256"], "model"),
    }
    feature_version = str(manifest["feature_version"])
    if feature_version.lower() != hashes["encoder_sha256"].lower():
        raise ValueError("V2 yêu cầu feature_version bằng encoder_sha256")

    metadata = {
        "manifest": manifest_path.as_posix(),
        "format": FORMAT_V2,
        "feature_version": feature_version,
        "encoder_checkpoint": encoder_path.as_posix(),
        "model": model_path.as_posix(),
        **hashes,
    }
    optional_files = (
        ("predictions", "predictions_sha256", "predictions"),
        ("blind_predictions", "blind_predictions_sha256", "blind_predictions"),
        ("fit_report", "fit_report_sha256", "fit_report"),
        ("blind_manifest", "blind_manifest_sha256", "blind_manifest"),
    )
    for key, hash_key, label in optional_files:
        if manifest.get(key):
            path = _resolve(base, manifest[key])
            if manifest.get(hash_key):
                hashes[hash_key] = _verify(path, manifest[hash_key], label)
            elif key in ("predictions", "blind_predictions"):
                raise ValueError(f"manifest thiếu {hash_key} cho {label}")
            metadata[key] = path.as_posix()
        elif manifest.get(hash_key):
            raise ValueError(f"có {hash_key} nhưng thiếu {key}")
    metadata.update(hashes)

    artifact = _load_joblib_compatible(model_path)
    artifact_info = _artifact_metadata(manifest, artifact, hashes, feature_version)
    feature_dim = int(manifest.get("feature_dim", V2_FEATURE_DIM))
    if feature_dim <= 0:
        raise ValueError("feature_dim phải dương")
    metadata.update({
        **artifact_info,
        "feature_dim": feature_dim,
    })
    predict_features = _make_v2_predictor(artifact["model"], feature_dim)

    # Checkpoint encoder được nạp lười ở lần gọi obs đầu tiên; vẫn kiểm hash
    # ngay khi nạp manifest và giữ nguyên trạng thái đóng băng/không gradient.
    encoder_cache = {}

    def get_encoder():
        if "encoder" not in encoder_cache:
            from mario_ppo.evaluate import load_model

            model, _ = load_model(encoder_path, device)
            encoder = model.encoder.to(device).eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
            encoder_cache["encoder"] = encoder
        return encoder_cache["encoder"]

    class _LazyEncoder:
        def __call__(self, obs):
            return get_encoder()(obs)

    predict_obs = feature_u_predictor(_LazyEncoder(), predict_features)
    return LoadedFrozenPredictor(predict_obs, metadata, predict_features=predict_features)


def _load_v1(manifest_path, manifest, *, device="cpu"):
    base = manifest_path.parent
    required = ("encoder_checkpoint", "encoder_sha256", "plugin", "plugin_sha256",
                "factory", "model", "model_sha256")
    missing = [key for key in required if not manifest.get(key)]
    if missing:
        raise ValueError(f"manifest thiếu khóa: {missing}")

    encoder_path = _resolve(base, manifest["encoder_checkpoint"])
    plugin_path = _resolve(base, manifest["plugin"])
    model_path = _resolve(base, manifest["model"])
    hashes = {
        "manifest_sha256": sha256_file(manifest_path),
        "encoder_sha256": _verify(encoder_path, manifest["encoder_sha256"], "encoder"),
        "plugin_sha256": _verify(plugin_path, manifest["plugin_sha256"], "plugin"),
        "model_sha256": _verify(model_path, manifest["model_sha256"], "model"),
    }
    mean = std = None
    if manifest.get("normalizer"):
        normalizer_path = _resolve(base, manifest["normalizer"])
        hashes["normalizer_sha256"] = _verify(
            normalizer_path, manifest.get("normalizer_sha256"), "normalizer")
        mean, std = load_normalizer(normalizer_path)
    elif manifest.get("normalizer_sha256"):
        raise ValueError("có normalizer_sha256 nhưng thiếu normalizer")

    # Nạp encoder bằng đúng hàm của evaluate.py để kiến trúc khớp checkpoint 1-4.
    from mario_ppo.evaluate import load_model

    model, _ = load_model(encoder_path, device)
    encoder = model.encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    predictor = _load_factory(plugin_path, manifest["factory"], model_path,
                              manifest.get("factory_kwargs", {}))
    predict = feature_u_predictor(encoder, predictor, mean=mean, std=std)

    predictions = manifest.get("predictions")
    if predictions:
        predictions_path = _resolve(base, predictions)
        if manifest.get("predictions_sha256"):
            hashes["predictions_sha256"] = _verify(
                predictions_path, manifest["predictions_sha256"], "predictions")
        hashes["predictions"] = predictions_path.as_posix()

    metadata = {
        "manifest": manifest_path.as_posix(),
        "format": FORMAT,
        "feature_version": manifest.get("feature_version"),
        "predictions": predictions,
        **hashes,
    }
    return LoadedFrozenPredictor(predict, metadata)


def load_frozen_predictor(manifest_path, *, device="cpu"):
    """Kiểm hash rồi nạp encoder đóng băng + chuẩn hóa + predictor từ manifest."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmt = manifest.get("format")
    if fmt == FORMAT:
        return _load_v1(manifest_path, manifest, device=device)
    if fmt == FORMAT_V2:
        return _load_v2(manifest_path, manifest, device=device)
    raise ValueError(f"manifest phải có format {FORMAT} hoặc {FORMAT_V2}")


def _load_obs(path):
    with np.load(path, allow_pickle=False) as data:
        if "obs" not in data:
            raise ValueError("obs npz cần khóa obs")
        obs = data["obs"]
    return torch.as_tensor(np.asarray(obs))


def _load_features(path):
    with np.load(path, allow_pickle=False) as data:
        if "features" not in data:
            raise ValueError("features npz cần khóa features")
        features = np.asarray(data["features"])
        if "state_id" in data and len(data["state_id"]) != features.shape[0]:
            raise ValueError("state_id và features không cùng số hàng")
    return torch.as_tensor(features, dtype=torch.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--obs-npz", type=Path, default=None,
                        help="tệp có mảng obs uint8 (B, C, 84, 84) để kiểm tra nạp")
    parser.add_argument("--features-npz", type=Path, default=None,
                        help="tệp có mảng features (B, 512) thô cho manifest V2")
    args = parser.parse_args(argv)
    predictor = load_frozen_predictor(args.manifest)
    print(json.dumps(predictor.metadata, indent=2, ensure_ascii=False))
    if args.obs_npz is not None:
        obs = _load_obs(args.obs_npz)
        u = predictor(obs)
        beta = beta_from_u(u)
        print(f"u: shape={tuple(u.shape)} min={float(u.min()):.6f} "
              f"max={float(u.max()):.6f} mean={float(u.mean()):.6f}")
        print(f"beta: min={float(beta.min()):.6f} max={float(beta.max()):.6f} "
              f"mean={float(beta.mean()):.6f}")
    if args.features_npz is not None:
        if predictor.predict_features is None:
            raise ValueError("manifest này không hỗ trợ predict_features")
        features = _load_features(args.features_npz)
        u = predictor.predict_features(features)
        beta = beta_from_u(u)
        print(f"u(features): shape={tuple(u.shape)} min={float(u.min()):.6f} "
              f"max={float(u.max()):.6f} mean={float(u.mean()):.6f}")
        print(f"beta(features): min={float(beta.min()):.6f} max={float(beta.max()):.6f} "
              f"mean={float(beta.mean()):.6f}")


if __name__ == "__main__":
    main()
