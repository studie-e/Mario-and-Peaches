"""Kiểm giao diện nạp predictor đóng băng, cấu hình và loss phụ của Chi.

Các fixture trong tệp này đều được đánh dấu ``TEST-ONLY`` và chỉ dùng để kiểm
giao diện. Không có kết quả thí nghiệm giả nào được ghi vào báo cáo.
"""
import csv
import hashlib
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

import scripts.audit_ppo_adaptive_data as audit
import scripts.chi_adaptive_train as adaptive_train
import scripts.chi_predictor_loader as loader

PILOT = Path("results/ppo-adaptive/hien-v2/pilot")
DEMO = Path("results/ppo-adaptive/hien-v2/demo")
WAVE1 = Path("results/ppo-adaptive/hien-v2/wave1")
V2_MANIFEST = Path("results/ppo-adaptive/chi-verify-20261222/linh-v2-manifest.json")


def _base_cfg(**adaptive):
    cfg = OmegaConf.create({
        "env": {"frame_stack": 4, "size": 84},
        "algo": {"ent_coef": 0.01, "lr": 1e-4, "update_epochs": 4, "num_minibatches": 8},
    })
    if adaptive:
        cfg.adaptive = OmegaConf.create(adaptive)
    return cfg


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _TinyModel(nn.Module):
    def __init__(self, obs_dim=4, n_actions=3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, 16), nn.Tanh())
        self.pi = nn.Linear(16, n_actions)
        self.v = nn.Linear(16, 1)

    def forward(self, obs):
        h = self.body(obs.float())
        return self.pi(h), self.v(h).squeeze(-1)


def _batch(model, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 4, generator=g)
    with torch.no_grad():
        logits, values = model(obs)
        dist = torch.distributions.Categorical(logits=logits)
        actions = torch.multinomial(dist.probs, 1, generator=g)[:, 0]
        old_logp = dist.log_prob(actions)
    adv = torch.randn(n, generator=g)
    return {"obs": obs, "actions": actions, "old_logp": old_logp,
            "old_values": values, "advantages": adv, "returns": values + adv}


# ---- chi_predictor_loader -------------------------------------------------

def test_sha_verify_and_normalizer(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"TEST-ONLY data")
    digest = loader.sha256_file(path)
    assert digest == _sha(path)
    assert loader._verify(path, digest, "data") == digest
    with pytest.raises(ValueError, match="Sai SHA-256"):
        loader._verify(path, "0" * 64, "data")
    with pytest.raises(ValueError):
        loader._verify(path, None, "data")

    npz = tmp_path / "normalizer.npz"
    np.savez(npz, mean=np.array([1.0, 2.0], dtype=np.float64),
             std=np.array([0.5, 2.0], dtype=np.float32))
    mean, std = loader.load_normalizer(npz)
    assert mean.dtype == torch.float32 and std.dtype == torch.float32
    assert mean.tolist() == pytest.approx([1.0, 2.0])
    assert std.tolist() == pytest.approx([0.5, 2.0])

    js = tmp_path / "normalizer.json"
    js.write_text(json.dumps({"mean": [0.0, 1.0], "std": [1.0, 4.0]}), encoding="utf-8")
    mean_j, std_j = loader.load_normalizer(js)
    assert mean_j.tolist() == pytest.approx([0.0, 1.0])
    assert std_j.tolist() == pytest.approx([1.0, 4.0])

    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, mean=np.array([0.0]), std=np.array([0.0]))
    with pytest.raises(ValueError):
        loader.load_normalizer(bad_npz)
    missing_keys = tmp_path / "missing_keys.json"
    missing_keys.write_text(json.dumps({"mean": [0.0]}), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_normalizer(missing_keys)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"mean": [0.0], "std": [1.0, 2.0]}), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_normalizer(bad_json)


def _predictor_fixture(tmp_path, monkeypatch, *, plugin_body=None):
    plugin = tmp_path / "plugin.py"
    plugin.write_text(plugin_body or """
import torch

class _TestOnlyPredictor:
    def __init__(self, model_path, scale=1.0):
        self.model_path = model_path
        self.scale = float(scale)
        self.grad_flags = []

    def __call__(self, features):
        self.grad_flags.append(torch.is_grad_enabled())
        return torch.sigmoid(features[:, 0] * self.scale)

def load_predictor(model_path, **kwargs):
    return _TestOnlyPredictor(model_path, **kwargs)
""", encoding="utf-8")
    encoder_file = tmp_path / "encoder.pt"
    encoder_file.write_bytes(b"TEST-ONLY encoder fixture")
    model_file = tmp_path / "model.bin"
    model_file.write_bytes(b"TEST-ONLY predictor model fixture")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("state_id,split,model,score\nTEST-ONLY,train,TEST-ONLY,0.5\n",
                           encoding="utf-8")
    normalizer = tmp_path / "normalizer.npz"
    np.savez(normalizer, mean=np.zeros(3, dtype=np.float32),
             std=np.full(3, 2.0, dtype=np.float32))
    manifest = {
        "format": loader.FORMAT,
        "encoder_checkpoint": "encoder.pt",
        "encoder_sha256": _sha(encoder_file),
        "normalizer": "normalizer.npz",
        "normalizer_sha256": _sha(normalizer),
        "plugin": "plugin.py",
        "plugin_sha256": _sha(plugin),
        "factory": "load_predictor",
        "factory_kwargs": {"scale": 1.5},
        "model": "model.bin",
        "model_sha256": _sha(model_file),
        "feature_version": "TEST-ONLY-fixture-v1",
        "predictions": "predictions.csv",
        "predictions_sha256": _sha(predictions),
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    class _EncoderModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(4, 3))

    encoder_model = _EncoderModel()
    monkeypatch.setattr("mario_ppo.evaluate.load_model",
                        lambda path, device="cpu": (encoder_model, {}))
    return manifest_path, manifest, encoder_model, normalizer


def test_load_frozen_predictor_full_fixture(tmp_path, monkeypatch):
    manifest_path, manifest, encoder_model, normalizer = _predictor_fixture(tmp_path, monkeypatch)
    predictor = loader.load_frozen_predictor(manifest_path)
    assert isinstance(predictor, loader.LoadedFrozenPredictor)
    meta = predictor.metadata
    assert meta["format"] == loader.FORMAT
    assert meta["feature_version"] == "TEST-ONLY-fixture-v1"
    assert meta["encoder_sha256"] == manifest["encoder_sha256"]
    assert meta["plugin_sha256"] == manifest["plugin_sha256"]
    assert meta["model_sha256"] == manifest["model_sha256"]
    assert meta["normalizer_sha256"] == manifest["normalizer_sha256"]
    assert meta["predictions_sha256"] == manifest["predictions_sha256"]
    assert meta["manifest_sha256"] == _sha(manifest_path)
    assert meta["predictions"] == (tmp_path / "predictions.csv").as_posix()

    obs = torch.randint(0, 256, (5, 1, 2, 2), dtype=torch.uint8)
    u = predictor(obs)
    assert u.shape == (5,) and not u.requires_grad
    assert torch.all((u >= 0) & (u <= 1))
    with torch.no_grad():
        features = encoder_model.encoder(obs.float() / 255.0)
        mean, std = loader.load_normalizer(normalizer)
        expected = torch.sigmoid(((features - mean) / std)[:, 0] * 1.5)
    assert torch.allclose(u, expected, atol=1e-6)
    assert all(p.grad is None for p in encoder_model.encoder.parameters())
    assert all(not p.requires_grad for p in encoder_model.encoder.parameters())


@pytest.mark.parametrize("field", [
    "encoder_sha256", "plugin_sha256", "model_sha256",
    "normalizer_sha256", "predictions_sha256",
])
def test_load_frozen_predictor_rejects_bad_hash(tmp_path, monkeypatch, field):
    manifest_path, manifest, _, _ = _predictor_fixture(tmp_path, monkeypatch)
    manifest[field] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Sai SHA-256"):
        loader.load_frozen_predictor(manifest_path)


def test_load_frozen_predictor_manifest_validation(tmp_path, monkeypatch):
    manifest_path, manifest, _, _ = _predictor_fixture(tmp_path, monkeypatch)
    bad = dict(manifest, format="wrong-format")
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest)
    del bad["model"]
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="thiếu khóa"):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest)
    del bad["normalizer_sha256"]
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest)
    bad.pop("normalizer")
    bad["normalizer_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest, factory="missing_factory")
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_frozen_predictor(manifest_path)

    bad_plugin = tmp_path / "bad_plugin.py"
    bad_plugin.write_text("def load_predictor(model_path, **kwargs):\n    return 5\n",
                          encoding="utf-8")
    bad = dict(manifest, plugin="bad_plugin.py", plugin_sha256=_sha(bad_plugin))
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_frozen_predictor(manifest_path)


def test_loader_cli_obs_and_load_obs(tmp_path, monkeypatch, capsys):
    manifest_path, _, _, _ = _predictor_fixture(tmp_path, monkeypatch)
    obs_path = tmp_path / "obs.npz"
    np.savez(obs_path, obs=np.zeros((2, 1, 2, 2), dtype=np.uint8))
    loader.main(["--manifest", str(manifest_path), "--obs-npz", str(obs_path)])
    out = capsys.readouterr().out
    assert "TEST-ONLY-fixture-v1" in out and "u: shape=(2,)" in out and "beta:" in out
    no_obs = tmp_path / "no_obs.npz"
    np.savez(no_obs, other=np.zeros(1))
    with pytest.raises(ValueError):
        loader._load_obs(no_obs)


def _v2_predictor_fixture(tmp_path, monkeypatch, feature_dim=512):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(20261222)
    x = rng.normal(size=(8, feature_dim)).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    estimator = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(4,), max_iter=30, random_state=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(x, y)

    encoder_file = tmp_path / "encoder.pt"
    encoder_file.write_bytes(b"TEST-ONLY V2 encoder fixture")
    encoder_sha = _sha(encoder_file)
    model_file = tmp_path / "model.joblib"
    artifact = {
        "model": estimator,
        "model_name": "mlp",
        "feature_version": encoder_sha,
        "protocol_version": 2,
        "label": "D >= 0.5",
        "threshold_D": 0.5,
    }
    joblib.dump(artifact, model_file)

    predictions = tmp_path / "predictions.csv"
    predictions.write_text("state_id,split,model,score\nTEST-ONLY,train,TEST-ONLY,0.5\n",
                           encoding="utf-8")
    blind_predictions = tmp_path / "blind_predictions.csv"
    blind_predictions.write_text(
        "state_id,split,model,score\nTEST-ONLY,test,TEST-ONLY,0.5\n", encoding="utf-8")
    fit_report = tmp_path / "fit_report.json"
    fit_report.write_text(json.dumps({
        "protocol_version": 2, "label": "D >= 0.5", "threshold_D": 0.5,
        "selected_model": "mlp", "feature_version": encoder_sha,
        "note": "TEST-ONLY fixture",
    }), encoding="utf-8")
    blind_manifest = tmp_path / "blind_manifest.json"
    blind_manifest.write_text(json.dumps({
        "model_sha256": _sha(model_file), "predictions_sha256": _sha(blind_predictions),
        "model": "mlp", "states": 1, "label": "D >= 0.5",
        "feature_version": encoder_sha, "test_feature_version_declared": False,
    }), encoding="utf-8")
    manifest = {
        "format": loader.FORMAT_V2,
        "encoder_checkpoint": "encoder.pt",
        "encoder_sha256": encoder_sha,
        "model": "model.joblib",
        "model_sha256": _sha(model_file),
        "model_name": "mlp",
        "protocol_version": 2,
        "label": "D >= 0.5",
        "threshold_D": 0.5,
        "feature_dim": feature_dim,
        "feature_version": encoder_sha,
        "predictions": "predictions.csv",
        "predictions_sha256": _sha(predictions),
        "blind_predictions": "blind_predictions.csv",
        "blind_predictions_sha256": _sha(blind_predictions),
        "fit_report": "fit_report.json",
        "fit_report_sha256": _sha(fit_report),
        "blind_manifest": "blind_manifest.json",
        "blind_manifest_sha256": _sha(blind_manifest),
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    class _EncoderModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(4, feature_dim))

    encoder_model = _EncoderModel()
    calls = []

    def fake_load_model(path, device="cpu"):
        calls.append((Path(path), device))
        return encoder_model, {}

    monkeypatch.setattr("mario_ppo.evaluate.load_model", fake_load_model)
    return manifest_path, manifest, model_file, estimator, encoder_model, calls, rng


def test_load_frozen_predictor_v2_fixture_and_lazy_encoder(tmp_path, monkeypatch):
    manifest_path, manifest, model_file, estimator, encoder_model, calls, rng = \
        _v2_predictor_fixture(tmp_path, monkeypatch)
    predictor = loader.load_frozen_predictor(manifest_path)
    assert calls == [], "encoder phải được nạp lười sau khi kiểm manifest"
    meta = predictor.metadata
    assert meta["format"] == loader.FORMAT_V2
    assert meta["feature_version"] == manifest["encoder_sha256"]
    assert meta["encoder_sha256"] == manifest["encoder_sha256"]
    assert meta["model_sha256"] == manifest["model_sha256"]
    assert meta["predictions_sha256"] == manifest["predictions_sha256"]
    assert meta["blind_predictions_sha256"] == manifest["blind_predictions_sha256"]
    assert meta["fit_report_sha256"] == manifest["fit_report_sha256"]
    assert meta["blind_manifest_sha256"] == manifest["blind_manifest_sha256"]
    assert meta["manifest_sha256"] == _sha(manifest_path)
    assert meta["model_name"] == "mlp" and meta["protocol_version"] == 2
    assert meta["label"] == "D >= 0.5" and meta["threshold_D"] == 0.5
    assert meta["feature_dim"] == 512
    assert meta["model"] == model_file.as_posix()

    probe = rng.normal(size=(5, 512)).astype(np.float32)
    expected = estimator.predict_proba(probe)[:, 1].astype(np.float64)
    u = predictor.predict_features(torch.as_tensor(probe))
    assert u.shape == (5,) and not u.requires_grad
    assert torch.allclose(u.double(), torch.as_tensor(expected, dtype=torch.float64),
                          atol=1e-6, rtol=0)
    u_np = predictor.predict_features(probe)
    assert torch.allclose(u, u_np)
    with pytest.raises(ValueError):
        predictor.predict_features(torch.zeros(5, 511))
    with pytest.raises(ValueError):
        predictor.predict_features(torch.full((5, 512), float("nan")))
    with pytest.raises(ValueError):
        predictor.predict_features(torch.zeros(0, 512))

    g = torch.Generator().manual_seed(7)
    obs = torch.randint(0, 256, (4, 1, 2, 2), dtype=torch.uint8, generator=g)
    u_obs = predictor(obs)
    assert len(calls) == 1 and calls[0][0] == tmp_path / "encoder.pt"
    assert u_obs.shape == (4,) and not u_obs.requires_grad
    with torch.no_grad():
        features = encoder_model.encoder(obs.float() / 255.0)
        expected_obs = estimator.predict_proba(features.numpy().astype(np.float32))[:, 1]
    assert torch.allclose(u_obs, torch.as_tensor(expected_obs, dtype=torch.float32),
                          atol=1e-6, rtol=0)
    assert all(p.grad is None for p in encoder_model.encoder.parameters())
    assert all(not p.requires_grad for p in encoder_model.encoder.parameters())
    predictor(obs)
    assert len(calls) == 1


@pytest.mark.parametrize("field", [
    "encoder_sha256", "model_sha256", "predictions_sha256",
    "blind_predictions_sha256", "fit_report_sha256", "blind_manifest_sha256",
])
def test_load_frozen_predictor_v2_rejects_bad_hash(tmp_path, monkeypatch, field):
    manifest_path, manifest, *_ = _v2_predictor_fixture(tmp_path, monkeypatch)
    manifest[field] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Sai SHA-256"):
        loader.load_frozen_predictor(manifest_path)


def test_load_frozen_predictor_v2_manifest_and_artifact_validation(tmp_path, monkeypatch):
    import joblib

    manifest_path, manifest, model_file, estimator, *_ = _v2_predictor_fixture(
        tmp_path, monkeypatch)

    bad = dict(manifest)
    del bad["model"]
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="thiếu khóa"):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest, feature_version="TEST-ONLY-sai-encoder")
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_version"):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest)
    del bad["blind_predictions_sha256"]
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="blind_predictions_sha256"):
        loader.load_frozen_predictor(manifest_path)

    bad = dict(manifest)
    del bad["predictions"]
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        loader.load_frozen_predictor(manifest_path)

    def write_artifact(**changes):
        artifact = {
            "model": estimator,
            "model_name": "mlp",
            "feature_version": manifest["encoder_sha256"],
            "protocol_version": 2,
            "label": "D >= 0.5",
            "threshold_D": 0.5,
            **changes,
        }
        joblib.dump(artifact, model_file)

    for changes in (
        {"protocol_version": 1},
        {"label": "D_cv >= 0.5"},
        {"threshold_D": 0.4},
        {"feature_version": "TEST-ONLY-sai-artifact"},
        {"model_name": "tree"},
    ):
        write_artifact(**changes)
        fresh = dict(manifest, model_sha256=_sha(model_file))
        manifest_path.write_text(json.dumps(fresh), encoding="utf-8")
        with pytest.raises(ValueError):
            loader.load_frozen_predictor(manifest_path)

    write_artifact(model=estimator)
    fresh = dict(manifest, model_sha256=_sha(model_file))
    manifest_path.write_text(json.dumps(fresh), encoding="utf-8")
    artifact = joblib.load(model_file)
    artifact["model"] = "TEST-ONLY-not-a-model"
    joblib.dump(artifact, model_file)
    bad_model = dict(manifest, model_sha256=_sha(model_file))
    manifest_path.write_text(json.dumps(bad_model), encoding="utf-8")
    with pytest.raises(ValueError, match="predict_proba"):
        loader.load_frozen_predictor(manifest_path)


def test_loader_cli_v2_features_output(tmp_path, monkeypatch, capsys):
    manifest_path, manifest, _, estimator, _, calls, rng = _v2_predictor_fixture(
        tmp_path, monkeypatch)
    probe = rng.normal(size=(3, 512)).astype(np.float32)
    np.savez(tmp_path / "features.npz", state_id=np.array(["TEST-ONLY-A", "TEST-ONLY-B",
                                                          "TEST-ONLY-C"]),
             features=probe)
    loader.main(["--manifest", str(manifest_path),
                 "--features-npz", str(tmp_path / "features.npz")])
    out = capsys.readouterr().out
    assert loader.FORMAT_V2 in out
    assert "u(features): shape=(3,)" in out
    assert "beta(features): min=" in out and "max=" in out and "mean=" in out
    assert calls == []


def test_load_frozen_predictor_v2_real_artifact_validation_and_blind():
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    if not V2_MANIFEST.exists():
        pytest.skip("chưa có manifest V2")
    predictor = loader.load_frozen_predictor(V2_MANIFEST)
    meta = predictor.metadata
    assert meta["format"] == loader.FORMAT_V2
    assert meta["model_sha256"] == (
        "15eec777c2d1477ed40c67f471dbc72951bee2dff39ceec2c753497ac08c7a7c")
    assert meta["encoder_sha256"] == (
        "8bc52f82efb61b2c57cdd2321ddd4d393726e628110d5a7db127ea655644d191")
    assert meta["feature_version"] == meta["encoder_sha256"]
    assert meta["label"] == "D >= 0.5" and meta["protocol_version"] == 2
    assert meta["threshold_D"] == 0.5 and meta["feature_dim"] == 512
    assert meta["predictions_sha256"] == (
        "ad7aa785bc6e19873f8edf0902cee49f5efd177db2ff64065257b1092581ba85")
    assert meta["blind_predictions_sha256"] == (
        "ea6e4af5be90cc6c6233506b2d8c46c160d1a20d88116d31f5c9e71eb01d7c65")

    with np.load(WAVE1 / "validation" / "features.npz", allow_pickle=False) as data:
        ids = [str(value) for value in data["state_id"].tolist()]
        features = np.asarray(data["features"], dtype=np.float32)
    assert len(ids) == 22 and features.shape == (22, 512)
    u = predictor.predict_features(torch.as_tensor(features, dtype=torch.float32))
    assert u.shape == (22,) and not u.requires_grad
    with (WAVE1 / "linh" / "fit" / "predictions.csv").open(
            newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("split") == "validation" and row.get("model") == "mlp"]
    stored = {row["state_id"]: float(row["score"]) for row in rows}
    assert set(stored) == set(ids)
    expected = np.asarray([stored[sid] for sid in ids], dtype=np.float64)
    assert float(np.max(np.abs(u.numpy().astype(np.float64) - expected))) <= 1e-6
    beta = loader.beta_from_u(u)
    assert float(beta.min()) >= 0.003 - 1e-7 and float(beta.max()) <= 0.03 + 1e-7

    with np.load(WAVE1 / "test" / "features.npz", allow_pickle=False) as data:
        test_ids = [str(value) for value in data["state_id"].tolist()]
        test_features = np.asarray(data["features"], dtype=np.float32)
    assert len(test_ids) == 55 and test_features.shape == (55, 512)
    u_test = predictor.predict_features(torch.as_tensor(test_features, dtype=torch.float32))
    assert u_test.shape == (55,) and not u_test.requires_grad
    with (WAVE1 / "linh" / "blind-test" / "predictions.csv").open(
            newline="", encoding="utf-8-sig") as stream:
        blind_rows = list(csv.DictReader(stream))
    blind = {row["state_id"]: float(row["score"]) for row in blind_rows}
    assert len(blind_rows) == 55 and set(blind) == set(test_ids)
    assert all(row.get("split") == "test" and row.get("model") == "mlp"
               for row in blind_rows)
    expected_test = np.asarray([blind[sid] for sid in test_ids], dtype=np.float64)
    assert float(np.max(np.abs(u_test.numpy().astype(np.float64) - expected_test))) <= 1e-6
    assert not (WAVE1 / "test" / "branches.csv").exists()
    assert not (WAVE1 / "test" / "metrics.csv").exists()


def test_official_adaptive_protocol_is_locked_not_launched_and_keeps_test_blind():
    protocol_path = Path(
        "results/ppo-adaptive/chi-verify-20261222/official-protocol.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert protocol["status"] == "locked_not_launched"
    assert protocol["training_launched"] is False
    assert protocol["data_protocol"]["wave1_test_labels_opened"] is False
    assert protocol["data_protocol"]["wave1_test_labels_used"] is False
    assert protocol["data_protocol"]["auxiliary_branch_loss"].startswith("disabled")
    assert protocol["training_design"]["train_seeds"] == [11, 22, 33]
    assert protocol["training_design"]["runs"] == 15
    assert "verify_chi_adaptive_start" in protocol["shared_start"]["verify_command"]
    assert protocol["beta_shuffle"]["name"] == (
        "rollout-level shuffled beta; keep beta attached to rollout samples")
    assert protocol["beta_shuffle"]["rng"].endswith("First rollout update uses j=1.")
    assert protocol["evaluation"]["validation_seeds"] == [8201, 8202, 8203]
    assert len(protocol["variants"]) == 5
    assert protocol["reporting_rules"]["no_long_run_without_separate_request"] is True

    image_check = json.loads(Path(
        "results/ppo-adaptive/chi-verify-20261222/real-image-input-verify.json"
    ).read_text(encoding="utf-8"))
    assert image_check["kind"] == "interface_check_only_not_training_result"
    assert image_check["all_passed"] is True
    assert image_check["observations"]["labels_accessed"] is False
    assert image_check["predictor"]["image_path_vs_raw_feature_path_max_abs_diff"] == 0.0
    assert image_check["ppo_update_interface"]["used_real_uint8_images"] is True
    assert image_check["ppo_update_interface"]["checkpoint_written"] is False
    assert image_check["test_labels_used"] is False


# ---- chi_adaptive_train ---------------------------------------------------

def test_prepare_config_defaults_and_disabled_toggle():
    cfg = _base_cfg()
    adaptive = adaptive_train.prepare_config(cfg)
    assert adaptive.enabled is False
    assert adaptive.beta_mode == "off" and float(adaptive.aux_coef) == 0.0
    assert list(adaptive.aux_splits) == ["train"]
    assert int(adaptive.aux_min_sets) == 5
    assert adaptive.aux_weight_metric == "D"
    assert list(adaptive.aux_exclude_checkpoints) == ["B22", "B33"]
    assert "adaptive" not in cfg
    assert list(adaptive_train.prepare_config(cfg).aux_splits) == ["train"]

    off = adaptive_train.prepare_config(_base_cfg(
        enabled=False, beta_mode="fixed", beta_value=0.02, aux_coef=0.5,
        aux_input="obs", aux_splits=["validation"], aux_exclude_checkpoints=[]))
    assert off.enabled is False and float(off.aux_coef) == 0.5


def test_prepare_config_validation_errors():
    bad_cases = [
        {"beta_mode": "bogus"},
        {"beta_min": 0.05, "beta_max": 0.01},
        {"beta_mode": "fixed", "beta_value": -0.01},
        {"beta_mode": "fixed", "beta_value": float("nan")},
        {"enabled": True, "beta_mode": "shuffled"},
        {"enabled": True, "beta_mode": "learned"},
        {"aux_coef": -0.1},
        {"aux_coef": float("nan")},
        {"aux_weight_metric": "bad"},
        {"enabled": True, "aux_coef": 0.1},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv"},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_input": "obs"},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_obs_npz": "o.npz", "aux_input": "features"},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_input": "bad"},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_feature_dim": 0},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_splits": ["validation"]},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_splits": ["final"]},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_splits": []},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_splits": ["pilot"]},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_min_sets": 4},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_exclude_checkpoints": ["B33"]},
        {"enabled": True, "aux_coef": 0.1, "aux_states": "s.csv", "aux_branches": "b.csv",
         "aux_features_npz": "f.npz", "aux_exclude_checkpoints": ["B22"]},
    ]
    for extra in bad_cases:
        with pytest.raises(ValueError):
            adaptive_train.prepare_config(_base_cfg(**extra))

    ok = adaptive_train.prepare_config(_base_cfg(
        enabled=True, beta_mode="fixed", beta_value=0.02, aux_coef=0.1,
        aux_states="s.csv", aux_branches="b.csv", aux_features_npz="f.npz",
        aux_input="features"))
    assert ok.enabled is True and float(ok.aux_coef) == 0.1


def test_build_aux_batch_real_wave1_features_and_weight_metric():
    base = dict(
        enabled=True, aux_coef=0.1,
        aux_states=(WAVE1 / "train" / "states.csv").as_posix(),
        aux_branches=(WAVE1 / "train" / "branches.csv").as_posix(),
        aux_features_npz=(WAVE1 / "train" / "features.npz").as_posix(),
        aux_input="features")
    cfg = _base_cfg(**base)
    adaptive = adaptive_train.prepare_config(cfg)
    assert list(adaptive.aux_splits) == ["train"]
    assert adaptive.aux_weight_metric == "D" and int(adaptive.aux_min_sets) == 5
    batch, summary = adaptive_train.build_aux_batch(cfg, adaptive)
    assert summary["input_kind"] == "features"
    assert summary["splits"] == ["train"]
    assert summary["weight_metric"] == "D"
    assert summary["primary_label"] == "D >= 0.5"
    assert summary["exclude_checkpoints"] == ["B22", "B33"]
    assert summary["states_available"] == 116
    assert summary["branches_available"] == 4060
    assert summary["states_used"] == 34
    assert summary["states_used"] == len(summary["state_ids"])
    assert summary["state_ids"][0] == "B11-50003-1"
    assert summary["state_ids"][-1] == "C33-50008-2"
    assert sum(float(value) >= 0.5 - 1e-9 for value in summary["D"]) == 14
    assert summary["weights"][:3] == pytest.approx(
        [1 / 7, 1 / 7, 1 / 7], abs=1e-6)
    assert float(np.sum(summary["weights"])) == pytest.approx(11.857142, abs=1e-5)
    assert all(not sid.startswith(("B22", "B33")) for sid in summary["state_ids"])
    assert summary["features_npz_sha256"] == loader.sha256_file(
        WAVE1 / "train" / "features.npz")
    assert summary["states_sha256"] == loader.sha256_file(WAVE1 / "train" / "states.csv")
    assert summary["branches_sha256"] == loader.sha256_file(WAVE1 / "train" / "branches.csv")
    assert batch["features"].shape == (34, 512) and batch["features"].dtype == torch.float32
    assert batch["target_probs"].shape == (34, 7) and batch["weights"].shape == (34,)
    assert torch.allclose(batch["target_probs"].sum(-1), torch.ones(34), atol=1e-5)

    cfg_cv = _base_cfg(**dict(base, aux_weight_metric="D_cv"))
    batch_cv, summary_cv = adaptive_train.build_aux_batch(
        cfg_cv, adaptive_train.prepare_config(cfg_cv))
    assert summary_cv["weight_metric"] == "D_cv"
    assert summary_cv["states_used"] == 17
    assert float(np.sum(summary_cv["weights"])) == pytest.approx(8.288095, abs=1e-5)
    assert batch_cv["features"].shape == (17, 512)

    cfg_too_few = _base_cfg(**dict(base, aux_min_sets=4))
    with pytest.raises(ValueError, match="aux_min_sets"):
        adaptive_train.prepare_config(cfg_too_few)

    cfg_demo = _base_cfg(
        enabled=True, aux_coef=0.1,
        aux_states=(DEMO / "states.csv").as_posix(),
        aux_branches=(DEMO / "branches.csv").as_posix(),
        aux_features_npz=(DEMO / "features.npz").as_posix(),
        aux_input="features")
    with pytest.raises(ValueError, match="không có trạng thái loss phụ"):
        adaptive_train.build_aux_batch(cfg_demo, adaptive_train.prepare_config(cfg_demo))


def test_load_aux_features_and_obs_synthetic_marked(tmp_path):
    feats = tmp_path / "features.npz"
    np.savez(feats, state_id=np.array(["TEST-ONLY-A"]),
             features=np.arange(4, dtype=np.float32).reshape(1, 4))
    loaded = adaptive_train._load_aux_features(feats, ["TEST-ONLY-A"], 4)
    assert loaded["TEST-ONLY-A"].shape == (4,) and loaded["TEST-ONLY-A"].dtype == np.float32
    with pytest.raises(ValueError):
        adaptive_train._load_aux_features(feats, ["TEST-ONLY-missing"], 4)
    with pytest.raises(ValueError):
        adaptive_train._load_aux_features(feats, ["TEST-ONLY-A"], 5)

    int_feats = tmp_path / "int_features.npz"
    np.savez(int_feats, state_id=np.array(["TEST-ONLY-A"]),
             features=np.arange(4, dtype=np.int32).reshape(1, 4))
    with pytest.raises(ValueError):
        adaptive_train._load_aux_features(int_feats, ["TEST-ONLY-A"], 4)

    nan_feats = tmp_path / "nan_features.npz"
    np.savez(nan_feats, state_id=np.array(["TEST-ONLY-A"]),
             features=np.array([[0.0, np.nan, 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        adaptive_train._load_aux_features(nan_feats, ["TEST-ONLY-A"], 4)

    obs = tmp_path / "obs.npz"
    np.savez(obs, state_id=np.array(["TEST-ONLY-A"]),
             obs=np.zeros((1, 1, 4, 4), dtype=np.uint8))
    loaded_obs = adaptive_train._load_aux_obs(obs, ["TEST-ONLY-A"], (1, 4, 4))
    assert loaded_obs["TEST-ONLY-A"].dtype == np.uint8
    assert loaded_obs["TEST-ONLY-A"].shape == (1, 4, 4)
    with pytest.raises(ValueError):
        adaptive_train._load_aux_obs(obs, ["TEST-ONLY-missing"], (1, 4, 4))
    with pytest.raises(ValueError):
        adaptive_train._load_aux_obs(obs, ["TEST-ONLY-A"], (4, 84, 84))

    float_obs = tmp_path / "float_obs.npz"
    np.savez(float_obs, state_id=np.array(["TEST-ONLY-A"]),
             obs=np.zeros((1, 1, 4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        adaptive_train._load_aux_obs(float_obs, ["TEST-ONLY-A"], (1, 4, 4))


def test_build_beta_modes_and_make_update(monkeypatch):
    off = adaptive_train.prepare_config(_base_cfg(enabled=True, beta_mode="off"))
    assert adaptive_train.build_beta(off)[:2] == (None, None)

    fixed = adaptive_train.prepare_config(_base_cfg(
        enabled=True, beta_mode="fixed", beta_value=0.02))
    fn, predictor, meta = adaptive_train.build_beta(fixed)
    assert callable(fn) and predictor is None and meta["beta_value"] == 0.02
    assert fn(torch.zeros(4, 1)).tolist() == pytest.approx([0.02] * 4)

    fake_predictor = lambda obs: torch.full((obs.shape[0],), 0.25)  # noqa: E731
    fake_predictor.metadata = {"test_only": True}
    monkeypatch.setattr(adaptive_train, "load_frozen_predictor",
                        lambda manifest: fake_predictor)
    shuffled = adaptive_train.prepare_config(_base_cfg(
        enabled=True, beta_mode="shuffled", predictor_manifest="TEST-ONLY-manifest.json"))
    fn_s, predictor_s, meta_s = adaptive_train.build_beta(shuffled, train_seed=11)
    assert callable(fn_s) and predictor_s is None
    assert meta_s["predictor"] == {"test_only": True}
    assert meta_s["shuffle_scope"] == "rollout"
    assert meta_s["shuffle_seed_base"] == 1_100_000
    assert meta_s["shuffle_seed_formula"] == (
        "100000 * train_seed + beta_shuffle_seed + rollout_index")
    assert fn_s.scope == "rollout" and fn_s.seed == 1_100_000
    assert fn_s(torch.zeros(4, 1)).tolist() == pytest.approx([0.00975] * 4)

    learned = adaptive_train.prepare_config(_base_cfg(
        enabled=True, beta_mode="learned", predictor_manifest="TEST-ONLY-manifest.json"))
    fn_l, predictor_l, meta_l = adaptive_train.build_beta(learned)
    assert fn_l is None and predictor_l is fake_predictor
    assert meta_l["predictor"] == {"test_only": True}

    original = lambda *args, **kwargs: "original"  # noqa: E731
    cfg = _base_cfg()
    assert adaptive_train.make_update(original, adaptive_train.build_context(cfg), cfg) is original
    cfg_off = _base_cfg(enabled=True, beta_mode="off", aux_coef=0.0)
    assert adaptive_train.make_update(
        original, adaptive_train.build_context(cfg_off), cfg_off) is original

    cfg_fixed = _base_cfg(enabled=True, beta_mode="fixed", beta_value=0.01)
    context = adaptive_train.build_context(cfg_fixed)
    update = adaptive_train.make_update(original, context, cfg_fixed)
    assert callable(update) and update is not original
    torch.manual_seed(0)
    model = _TinyModel()
    batch = _batch(model)
    algo_cfg = SimpleNamespace(
        clip_coef=0.2, vf_coef=1.0, ent_coef=0.01, norm_adv=False, clip_vloss=False,
        update_epochs=1, num_minibatches=1, max_grad_norm=0.5, target_kl=None)
    stats = update(model, torch.optim.SGD(model.parameters(), lr=1e-2), batch, algo_cfg)
    assert stats["minibatch_updates"] == 1
    assert stats["beta_mean"] == pytest.approx(0.01, abs=1e-6)


def test_build_context_and_protocol_recording(tmp_path):
    disabled = adaptive_train.build_context(_base_cfg())
    assert disabled["enabled"] is False and "beta_fn" not in disabled
    enabled = adaptive_train.build_context(_base_cfg(
        enabled=True, beta_mode="fixed", beta_value=0.02))
    assert enabled["enabled"] is True and callable(enabled["beta_fn"])
    assert enabled["aux_batch"] is None and enabled["aux_summary"] is None
    path = adaptive_train._protocol(enabled, _base_cfg(), tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["adaptive"]["enabled"] is True
    assert data["beta"]["beta_value"] == 0.02
    assert data["algo"]["aux_coef"] == 0.0
    assert len(data["ppo_adaptive_sha256"]) == 64


def test_main_dry_run_and_load_config(capsys):
    cfg, dry = adaptive_train.load_config(
        ["--config", "configs/default.yaml", "--dry-run", "adaptive.enabled=false"])
    assert dry is True and cfg.adaptive.enabled is False

    adaptive_train.main(["--config", "configs/default.yaml", "--dry-run"])
    data = json.loads(capsys.readouterr().out)
    assert data["enabled"] is False and data["adaptive"]["beta_mode"] == "off"

    args = [
        "--config", "configs/default.yaml", "--dry-run",
        "adaptive.enabled=true", "adaptive.beta_mode=fixed", "adaptive.beta_value=0.03",
        "adaptive.aux_coef=0.1",
        f"adaptive.aux_states={(WAVE1 / 'train' / 'states.csv').as_posix()}",
        f"adaptive.aux_branches={(WAVE1 / 'train' / 'branches.csv').as_posix()}",
        f"adaptive.aux_features_npz={(WAVE1 / 'train' / 'features.npz').as_posix()}",
        "adaptive.aux_input=features",
    ]
    adaptive_train.main(args)
    data = json.loads(capsys.readouterr().out)
    assert data["enabled"] is True
    assert data["aux_batch_shapes"]["features"] == [34, 512]
    assert data["aux"]["splits"] == ["train"]
    assert data["aux"]["weight_metric"] == "D"
    assert data["aux"]["states_used"] == 34
    assert data["aux"]["state_ids"][0] == "B11-50003-1"
    assert data["aux"]["state_ids"][-1] == "C33-50008-2"


def test_audit_real_data_and_conflict_handling(tmp_path):
    demo = audit.audit_folder("hien_demo", DEMO)
    assert demo["complete_sets"] == 15 and demo["states_with_complete_sets"] == 3
    assert demo["metric_mismatches"] == [] and demo["conflicting_keys"] == []
    pilot = audit.audit_folder("hien_pilot", PILOT)
    assert pilot["complete_sets"] == 120 and pilot["states_with_complete_sets"] == 24
    assert pilot["metric_mismatches"] == []
    assert audit.audit_splits()["errors"] == []
    label_rule = audit.audit_label_rule()
    assert label_rule["inconsistent"] is False
    assert label_rule["supplement_primary"] == "D >= 0.5"
    assert label_rule["supplement_secondary"] == "D_cv >= 0.5"
    assert label_rule["primary_rule"] == "D >= 0.5 - 1e-9"

    wave1_train = audit.audit_folder("wave1_train", WAVE1 / "train")
    assert wave1_train["states"] == 116 and wave1_train["branches"] == 4060
    assert wave1_train["complete_sets"] == 580
    assert wave1_train["states_with_complete_sets"] == 116
    assert wave1_train["metric_mismatches"] == []
    assert wave1_train["features"]["shape"] == [116, 512]
    wave1_val = audit.audit_folder("wave1_validation", WAVE1 / "validation")
    assert wave1_val["states"] == 22 and wave1_val["branches"] == 1540
    assert wave1_val["complete_sets"] == 220
    assert wave1_val["metric_mismatches"] == []
    wave1_test = audit.audit_folder("wave1_test", WAVE1 / "test")
    assert wave1_test["states"] == 55 and wave1_test["branches_present"] is False
    assert wave1_test["metrics_present"] is False and wave1_test["branches"] == 0
    assert wave1_test["features"]["shape"] == [55, 512]
    root = audit.audit_wave1_root()
    assert root["errors"] == []
    assert root["counts"] == root["counts_expected"]
    assert root["primary_label"] == "D >= 0.5"
    assert root["primary_positive_counts"] == {"train": 14, "validation": 6}
    assert root["secondary_positive_counts_D_cv"] == {"train": 11, "validation": 6}
    assert root["metrics_rows"] == 138 and root["metrics_has_test_ids"] is False
    assert root["test_labels_private"]["test_branches_present"] is False
    assert root["test_labels_private"]["test_metrics_present"] is False
    assert root["validation_branches_original"]["ok"] is True

    # Fixture TEST-ONLY: mâu thuẫn một hành động loại cả nhóm (state_id, seed).
    folder = tmp_path / "TEST-ONLY-folder"
    folder.mkdir()
    states = [{"state_id": "TEST-ONLY-S", "obs_hash": "h", "p0": "1", **{f"p{i}": "0" for i in range(1, 7)}}]
    branches = []
    for action in range(7):
        branches.append({"state_id": "TEST-ONLY-S", "continuation_seed": "1", "action": str(action),
                         "flag": "1" if action == 0 else "0", "end_x": "10",
                         "steps_left_used": "5", "valid": "1", "stop_reason": "timeout",
                         "obs_hash": "h"})
    branches.append({"state_id": "TEST-ONLY-S", "continuation_seed": "1", "action": "0",
                     "flag": "0", "end_x": "10", "steps_left_used": "5", "valid": "1",
                     "stop_reason": "timeout", "obs_hash": "h"})
    for name, rows in (("states.csv", states), ("branches.csv", branches), ("metrics.csv", [])):
        fields = list(rows[0]) if rows else ["state_id", "sets"]
        with (folder / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    result = audit.audit_folder("TEST-ONLY-folder", folder)
    assert result["complete_sets"] == 0
    assert result["conflicting_keys"] == [["TEST-ONLY-S", 1, 0]]
    assert result["conflicted_groups"] == [["TEST-ONLY-S", 1]]
