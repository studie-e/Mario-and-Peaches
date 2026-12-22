"""Kiểm tra mô-đun PPO thích nghi của Chi (β(s), loss phụ, tương đương PPO gốc, meta-gradient)."""
import csv
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from mario_ppo.ppo import ppo_loss, ppo_update
from mario_ppo.ppo_adaptive import (
    adaptive_ppo_loss,
    adaptive_ppo_update,
    aux_batch_from_targets,
    beta_from_u,
    branch_aux_loss,
    branch_aux_targets,
    constant_beta_fn,
    feature_u_predictor,
    meta_beta_gradient,
    meta_validation_loss,
    select_aux_targets,
    shuffled_beta_fn,
)

PILOT = Path("results/ppo-adaptive/hien-v2/pilot")
DEMO = Path("results/ppo-adaptive/hien-v2/demo")
WAVE1 = Path("results/ppo-adaptive/hien-v2/wave1")


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _cfg(**kw):
    base = dict(clip_coef=0.2, vf_coef=1.0, ent_coef=0.01, norm_adv=False, clip_vloss=False,
                update_epochs=1, num_minibatches=1, max_grad_norm=0.5, target_kl=None,
                aux_coef=0.0, aux_seed=0)
    base.update(kw)
    return SimpleNamespace(**base)


def _hand_batch():
    old_logp = torch.log(torch.tensor([2 / 3, 2 / 3, 1 / 3]))
    actions = torch.tensor([0, 0, 1])
    adv = torch.tensor([1.0, 1.0, -2.0])
    v_targ = torch.tensor([3.0, 3.0, 0.0])
    old_values = torch.full((3,), 2.0)
    theta = torch.tensor([math.log(3.0), 0.0], requires_grad=True)
    w = torch.tensor(2.2, requires_grad=True)
    logits = theta.expand(3, 2)
    dist = torch.distributions.Categorical(logits=logits)
    new_logp, entropy = dist.log_prob(actions), dist.entropy()
    values = w.expand(3)
    batch = dict(old_logp=old_logp, advantages=adv, returns=v_targ, old_values=old_values)
    return theta, w, new_logp, entropy, values, batch


class _TinyAC(nn.Module):
    def __init__(self, obs_dim=4, n_actions=3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, 32), nn.Tanh())
        self.pi, self.v = nn.Linear(32, n_actions), nn.Linear(32, 1)

    def forward(self, x):
        h = self.body(x.float())
        return self.pi(h), self.v(h).squeeze(-1)


class _TinyACDouble(nn.Module):
    def __init__(self, obs_dim=4, n_actions=3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, 16), nn.Tanh())
        self.pi, self.v = nn.Linear(16, n_actions), nn.Linear(16, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def _rollout(model, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    dtype = next(model.parameters()).dtype
    obs = torch.randn(n, 4, generator=g, dtype=dtype)
    with torch.no_grad():
        logits, values = model(obs)
        dist = torch.distributions.Categorical(logits=logits)
        actions = torch.multinomial(dist.probs, 1, generator=g)[:, 0]
        logp = dist.log_prob(actions)
    adv = torch.randn(n, generator=g, dtype=dtype)
    return dict(obs=obs, actions=actions, old_logp=logp, old_values=values, advantages=adv, returns=values + adv)


def _clone_model(model):
    import copy
    return copy.deepcopy(model)


def test_beta_from_u_bounds_shape_detach_and_invalid():
    u = torch.tensor([0.0, 0.25, 0.5, 1.0], requires_grad=True)
    beta = beta_from_u(u)
    assert beta.tolist() == pytest.approx([0.003, 0.00975, 0.0165, 0.03], abs=1e-7)
    assert not beta.requires_grad and beta.grad_fn is None
    # (B, 1) được chấp nhận; sai lệch số nhỏ quanh biên được kẹp
    assert beta_from_u(torch.tensor([[0.0], [1.0]])).tolist() == pytest.approx([0.003, 0.03])
    assert beta_from_u(torch.tensor([-1e-7, 1.0 + 1e-7])).tolist() == pytest.approx([0.003, 0.03])
    with pytest.raises(ValueError):
        beta_from_u(torch.tensor([-0.1, 0.5]))
    with pytest.raises(ValueError):
        beta_from_u(torch.tensor([0.5, 1.1]))
    with pytest.raises(ValueError):
        beta_from_u(torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        beta_from_u(torch.zeros(2, 2))
    with pytest.raises(ValueError):
        beta_from_u(torch.tensor([0.5]), beta_min=0.02, beta_max=0.01)


def test_adaptive_loss_none_beta_matches_original_exactly():
    _, _, new_logp, entropy, values, batch = _hand_batch()
    orig, orig_stats = ppo_loss(new_logp, entropy, values, batch, _cfg())
    orig.backward()
    # batch mới cho bản thích nghi
    theta, w, new_logp2, entropy2, values2, batch2 = _hand_batch()
    new_loss, new_stats = adaptive_ppo_loss(new_logp2, entropy2, values2, batch2, _cfg())
    new_loss.backward()
    assert new_loss.item() == pytest.approx(orig.item(), abs=1e-7)
    assert new_stats == pytest.approx(orig_stats, abs=1e-7)
    # so gradient theta/w với bản gốc tính lại
    theta_o, w_o, nl, ent, val, b = _hand_batch()
    lo, _ = ppo_loss(nl, ent, val, b, _cfg())
    lo.backward()
    assert theta.grad.tolist() == pytest.approx(theta_o.grad.tolist(), abs=1e-7)
    assert w.grad.item() == pytest.approx(w_o.grad.item(), abs=1e-7)


def test_adaptive_loss_constant_beta_matches_original_loss_and_grad():
    theta_o, w_o, nl, ent, val, b = _hand_batch()
    loss_o, stats_o = ppo_loss(nl, ent, val, b, _cfg(ent_coef=0.01))
    loss_o.backward()

    theta_a, w_a, nl_a, ent_a, val_a, b_a = _hand_batch()
    beta = torch.full((3,), 0.01)
    loss_a, stats_a = adaptive_ppo_loss(nl_a, ent_a, val_a, b_a, _cfg(ent_coef=0.01),
                                        beta_per_sample=beta)
    loss_a.backward()
    assert loss_a.item() == pytest.approx(loss_o.item(), abs=1e-7)
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"):
        assert stats_a[key] == pytest.approx(stats_o[key], abs=1e-7)
    assert stats_a["beta_mean"] == pytest.approx(0.01)
    assert theta_a.grad.tolist() == pytest.approx(theta_o.grad.tolist(), abs=1e-6)
    assert w_a.grad.item() == pytest.approx(w_o.grad.item(), abs=1e-6)


def test_adaptive_loss_state_beta_uses_mean_of_product():
    torch.manual_seed(3)
    logits = torch.tensor([[0.0, 0.0], [3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]], requires_grad=True)
    actions = torch.tensor([0, 1, 0, 1])
    dist = torch.distributions.Categorical(logits=logits)
    entropy = dist.entropy()
    new_logp = dist.log_prob(actions)
    values = torch.tensor([1.0, 2.0, 0.5, -1.0], requires_grad=True)
    batch = dict(old_logp=new_logp.detach() + 0.1,
                 advantages=torch.tensor([1.0, -0.5, 0.2, 0.7]),
                 returns=torch.tensor([1.5, 1.0, 0.0, 0.0]),
                 old_values=values.detach())
    # β cao đi với entropy thấp để mean(βH) khác mean(β)mean(H)
    beta = torch.tensor([0.03, 0.003, 0.03, 0.003])
    cfg = _cfg(ent_coef=0.99, vf_coef=0.5)
    loss, stats = adaptive_ppo_loss(new_logp, entropy, values, batch, cfg, beta_per_sample=beta)
    # tính tay độc lập
    ratio = (new_logp - batch["old_logp"]).exp()
    pg = -torch.min(ratio * batch["advantages"],
                    ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef) * batch["advantages"]).mean()
    vl = ((values - batch["returns"]) ** 2).mean()
    expected = pg + cfg.vf_coef * vl - (beta * entropy).mean()
    wrong = pg + cfg.vf_coef * vl - beta.mean() * entropy.mean()
    assert loss.item() == pytest.approx(expected.item(), abs=1e-7)
    assert not math.isclose(loss.item(), wrong.item(), abs_tol=1e-4)
    assert stats["beta_mean"] == pytest.approx(beta.mean().item())
    loss.backward()
    # gradient của logits khớp công thức tính tay: so với bản dựng lại độc lập
    logits_ref = logits.detach().clone().requires_grad_(True)
    dist_ref = torch.distributions.Categorical(logits=logits_ref)
    nl_ref = dist_ref.log_prob(actions)
    ent_ref = dist_ref.entropy()
    ratio_ref = (nl_ref - batch["old_logp"]).exp()
    pg_ref = -torch.min(ratio_ref * batch["advantages"],
                        ratio_ref.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef) * batch["advantages"]).mean()
    vl_ref = ((values.detach() - batch["returns"]) ** 2).mean()
    expected_ref = pg_ref + cfg.vf_coef * vl_ref - (beta * ent_ref).mean()
    expected_ref.backward()
    assert torch.allclose(logits.grad, logits_ref.grad, atol=1e-6)
    assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        adaptive_ppo_loss(new_logp, entropy, values, batch, cfg, beta_per_sample=torch.ones(2))
    with pytest.raises(ValueError):
        adaptive_ppo_loss(new_logp, entropy, values, batch, cfg,
                          beta_per_sample=torch.tensor([0.01, -0.01, 0.01, 0.01]))


def test_branch_aux_loss_hand_batch_and_weights():
    logits = torch.tensor([[0.0, 0.0], [math.log(3.0), 0.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    loss = branch_aux_loss(logits, target)
    expected = (-math.log(0.5) - math.log(0.25)) / 2
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    weighted = branch_aux_loss(logits, target, weights=torch.tensor([3.0, 1.0]))
    expected_w = (3 * -math.log(0.5) + 1 * -math.log(0.25)) / 4
    assert weighted.item() == pytest.approx(expected_w, abs=1e-6)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        branch_aux_loss(logits, torch.tensor([[0.6, 0.6], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        branch_aux_loss(logits, target, weights=torch.tensor([0.0, 0.0]))
    with pytest.raises(ValueError):
        branch_aux_loss(logits, target[:1])


def test_adaptive_update_turned_off_matches_original_update():
    torch.manual_seed(0)
    model_o = _TinyAC()
    model_a = _clone_model(model_o)
    batch = _rollout(model_o)
    opt_o = torch.optim.Adam(model_o.parameters(), lr=1e-2)
    opt_a = torch.optim.Adam(model_a.parameters(), lr=1e-2)
    cfg = _cfg(update_epochs=2, num_minibatches=4, vf_coef=0.5)
    torch.manual_seed(123)
    stats_o = ppo_update(model_o, opt_o, batch, cfg)
    torch.manual_seed(123)
    stats_a = adaptive_ppo_update(model_a, opt_a, batch, cfg)
    assert stats_a == pytest.approx(stats_o, abs=1e-7)
    for po, pa in zip(model_o.parameters(), model_a.parameters()):
        assert torch.allclose(po, pa, atol=1e-7)


def test_adaptive_update_constant_beta_matches_original_update():
    torch.manual_seed(0)
    model_o = _TinyAC()
    model_a = _clone_model(model_o)
    batch = _rollout(model_o)
    opt_o = torch.optim.Adam(model_o.parameters(), lr=1e-2)
    opt_a = torch.optim.Adam(model_a.parameters(), lr=1e-2)
    cfg = _cfg(update_epochs=2, num_minibatches=4, vf_coef=0.5, ent_coef=0.01)
    torch.manual_seed(123)
    stats_o = ppo_update(model_o, opt_o, batch, cfg)
    torch.manual_seed(123)
    stats_a = adaptive_ppo_update(model_a, opt_a, batch, cfg,
                                  beta_fn=lambda obs: torch.full((obs.shape[0],), 0.01))
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"):
        assert stats_a[key] == pytest.approx(stats_o[key], abs=1e-5)
    assert stats_a["minibatch_updates"] == stats_o["minibatch_updates"]
    for po, pa in zip(model_o.parameters(), model_a.parameters()):
        assert torch.allclose(po, pa, atol=1e-5)


def test_adaptive_update_u_predictor_is_no_grad_and_matches_minibatches():
    torch.manual_seed(0)
    model = _TinyAC()
    batch = _rollout(model, n=32, seed=5)
    seen_shapes, grad_flags, seen_rows, model_rows = [], [], [], []

    def predictor(obs):
        grad_flags.append(torch.is_grad_enabled())
        seen_shapes.append(tuple(obs.shape))
        seen_rows.append(obs.detach().clone())
        return torch.sigmoid(obs[:, 0] - 0.5)

    model.register_forward_pre_hook(lambda _m, args: model_rows.append(args[0].detach().clone()))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    cfg = _cfg(update_epochs=2, num_minibatches=4)
    torch.manual_seed(123)
    stats = adaptive_ppo_update(model, opt, batch, cfg, u_predictor=predictor)
    assert stats["minibatch_updates"] == 8
    assert all(math.isfinite(v) for v in stats.values())
    assert 0.003 <= stats["beta_mean"] <= 0.03
    assert grad_flags and not any(grad_flags)
    assert sum(s[0] for s in seen_shapes) == 2 * 32
    # predictor nhận đúng obs của từng minibatch sau khi xáo, cùng thứ tự với model
    assert len(model_rows) == len(seen_rows) == 8
    for pred_row, model_row in zip(seen_rows, model_rows):
        assert torch.equal(pred_row, model_row)
    # mỗi epoch predictor nhận đủ các hàng obs của batch, theo thứ tự đã xáo
    for epoch in range(2):
        rows = torch.cat(seen_rows[epoch * 4:(epoch + 1) * 4])
        assert rows.shape == batch["obs"].shape
        assert torch.allclose(rows.sort(dim=0).values, batch["obs"].sort(dim=0).values)
    assert not torch.equal(torch.cat(seen_rows[:4]), batch["obs"])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with pytest.raises(ValueError):
        adaptive_ppo_update(model, opt, batch, cfg, u_predictor=lambda obs: torch.full((obs.shape[0],), 1.5))


def test_adaptive_update_aux_loss_and_lambda_zero_switch():
    torch.manual_seed(0)
    model = _TinyAC()
    batch = _rollout(model, n=32, seed=7)
    aux_obs = torch.randn(16, 4)
    target = torch.softmax(torch.randn(16, 3), dim=-1)
    weights = torch.rand(16) + 0.1
    aux_batch = dict(obs=aux_obs, target_probs=target, weights=weights)

    model_zero = _clone_model(model)
    opt_zero = torch.optim.Adam(model_zero.parameters(), lr=1e-2)
    cfg_zero = _cfg(update_epochs=1, num_minibatches=2, aux_coef=0.0, aux_batch_size=8)
    torch.manual_seed(42)
    stats_zero = adaptive_ppo_update(model_zero, opt_zero, batch, cfg_zero, aux_batch=aux_batch)
    assert "aux_loss" not in stats_zero

    model_plain = _clone_model(model)
    opt_plain = torch.optim.Adam(model_plain.parameters(), lr=1e-2)
    torch.manual_seed(42)
    stats_plain = adaptive_ppo_update(model_plain, opt_plain, batch, cfg_zero)
    assert stats_zero == pytest.approx(stats_plain, abs=1e-7)
    for p0, p1 in zip(model_zero.parameters(), model_plain.parameters()):
        assert torch.allclose(p0, p1, atol=1e-7)

    model_aux = _clone_model(model)
    opt_aux = torch.optim.Adam(model_aux.parameters(), lr=1e-2)
    cfg_aux = _cfg(update_epochs=1, num_minibatches=2, aux_coef=0.5, aux_batch_size=8, aux_seed=0)
    torch.manual_seed(42)
    stats_aux = adaptive_ppo_update(model_aux, opt_aux, batch, cfg_aux, aux_batch=aux_batch)
    assert "aux_loss" in stats_aux and math.isfinite(stats_aux["aux_loss"])
    assert stats_aux["aux_loss"] > 0
    assert any(not torch.allclose(p0, p1) for p0, p1 in zip(model_plain.parameters(), model_aux.parameters()))


def test_meta_beta_gradient_matches_finite_difference():
    torch.manual_seed(0)
    model = _TinyACDouble().double()
    train_batch = _rollout(model, n=16, seed=1)
    val_batch = _rollout(model, n=16, seed=2)
    cfg = _cfg(norm_adv=False, clip_vloss=False, vf_coef=0.5, ent_coef=0.01)
    beta = 0.01
    inner_lr = 0.05
    _, analytic = meta_beta_gradient(model, train_batch, val_batch, cfg, beta, inner_lr=inner_lr)
    eps = 1e-4
    plus = meta_validation_loss(model, train_batch, val_batch, cfg, beta + eps, inner_lr=inner_lr)
    minus = meta_validation_loss(model, train_batch, val_batch, cfg, beta - eps, inner_lr=inner_lr)
    numeric = (plus - minus) / (2 * eps)
    assert math.isfinite(analytic) and abs(analytic) > 1e-8
    assert analytic == pytest.approx(numeric, rel=1e-4, abs=1e-8)


class _TinyImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(4, 3)

    def forward(self, obs):
        return self.linear(self.flatten(obs))


class _RecordingPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.seen = []
        self.grad_flags = []

    def forward(self, features):
        self.seen.append(features.detach().clone())
        self.grad_flags.append(torch.is_grad_enabled())
        return torch.sigmoid(features[:, 0] * self.scale)


class _TinyFeatureAC(nn.Module):
    def __init__(self, obs_dim=4, feat_dim=8, n_actions=3):
        super().__init__()
        self.encoder = nn.Linear(obs_dim, feat_dim)
        self.policy = nn.Linear(feat_dim, n_actions)
        self.value = nn.Linear(feat_dim, 1)

    def forward(self, obs):
        h = torch.tanh(self.encoder(obs.float()))
        return self.policy(h), self.value(h).squeeze(-1)


def _state(sid, obs_hash=None, status="ok"):
    row = {"state_id": sid, "checkpoint": "C11", "split": "pilot", "status": status,
           "obs_hash": obs_hash if obs_hash is not None else f"hash-{sid}"}
    for i in range(7):
        row[f"p{i}"] = str(1 / 7)
    return row


def _branch(sid, seed, action, flag, obs_hash=None, **kw):
    row = {
        "state_id": sid,
        "continuation_seed": str(seed),
        "action": str(action),
        "flag": str(flag),
        "end_x": str(100 + action),
        "steps_left_used": "50",
        "valid": "1",
        "stop_reason": "flag" if flag else "timeout",
        "obs_hash": obs_hash if obs_hash is not None else f"hash-{sid}",
    }
    row.update({key: str(value) for key, value in kw.items()})
    return row


def _complete(sid, seed, flags):
    return [_branch(sid, seed, action, flag) for action, flag in enumerate(flags)]


def test_feature_u_predictor_no_grad_and_normalization():
    torch.manual_seed(0)
    encoder = _TinyImageEncoder()
    predictor = _RecordingPredictor()
    obs = torch.randint(0, 256, (4, 1, 2, 2), dtype=torch.uint8)

    plain = feature_u_predictor(encoder, predictor)
    u = plain(obs)
    assert u.shape == (4,)
    assert not u.requires_grad and u.grad_fn is None
    assert predictor.grad_flags == [False]
    with torch.no_grad():
        raw = encoder(obs.float() / 255.0)
    assert torch.allclose(predictor.seen[-1], raw)
    assert all(p.grad is None for p in encoder.parameters())
    assert predictor.scale.grad is None

    mean = torch.tensor([0.1, 0.2, 0.3])
    std = torch.tensor([2.0, 4.0, 0.5])
    normed = feature_u_predictor(encoder, predictor, mean=mean, std=std)
    u2 = normed(obs.numpy())
    assert u2.shape == (4,)
    assert not u2.requires_grad
    with torch.no_grad():
        expected_features = (raw - mean) / std
        expected = torch.sigmoid(expected_features[:, 0] * predictor.scale)
    assert torch.allclose(predictor.seen[-1], expected_features, atol=1e-6)
    assert torch.allclose(u2, expected, atol=1e-6)

    with pytest.raises(ValueError):
        feature_u_predictor(encoder, predictor, mean=mean)
    with pytest.raises(ValueError):
        feature_u_predictor(encoder, predictor, std=std)
    with pytest.raises(ValueError):
        feature_u_predictor(encoder, predictor, mean=mean, std=torch.ones(2))
    with pytest.raises(ValueError):
        feature_u_predictor(encoder, predictor, mean=mean, std=torch.tensor([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError):
        feature_u_predictor(encoder, predictor, mean=torch.tensor([float("nan"), 0.0, 0.0]),
                            std=torch.ones(3))
    mismatched = feature_u_predictor(encoder, predictor, mean=torch.zeros(5), std=torch.ones(5))
    with pytest.raises(ValueError):
        mismatched(obs)


def test_constant_beta_fn_and_validation():
    fn = constant_beta_fn(0.02)
    out = fn(torch.zeros(5, 2))
    assert out.shape == (5,) and out.dtype == torch.float32
    assert torch.allclose(out, torch.full((5,), 0.02))
    fixed = constant_beta_fn(0.03, batch_size=3)
    assert fixed(torch.zeros(5, 2)).shape == (3,)
    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            constant_beta_fn(bad)


def test_shuffled_beta_fn_preserves_rollout_marginal_and_is_reproducible():
    obs = torch.arange(32, dtype=torch.float32).unsqueeze(1) / 31.0
    flags, chunks = [], []

    def predictor(x):
        flags.append(torch.is_grad_enabled())
        chunks.append(x.clone())
        return x[:, 0]

    fn_a = shuffled_beta_fn(predictor, seed=0, predictor_batch_size=8)
    fn_b = shuffled_beta_fn(predictor, seed=0, predictor_batch_size=8)
    fn_c = shuffled_beta_fn(predictor, seed=1, predictor_batch_size=8)
    assert fn_a.scope == "rollout" and fn_a.seed == 0
    state = torch.get_rng_state()
    beta_a = fn_a(obs)
    assert torch.equal(state, torch.get_rng_state())
    assert flags == [False] * 4
    assert torch.equal(torch.cat(chunks), obs)
    beta_b = fn_b(obs)
    beta_c = fn_c(obs)
    assert torch.equal(beta_a, beta_b)
    assert not torch.equal(beta_a, beta_c)
    expected = beta_from_u(obs[:, 0])
    assert torch.allclose(beta_a.sort().values, expected.sort().values)
    assert not torch.equal(beta_a, expected)
    assert beta_a.shape == (32,) and not beta_a.requires_grad
    assert 0.003 - 1e-7 <= float(beta_a.min()) and float(beta_a.max()) <= 0.03 + 1e-7

    generator = torch.Generator(device="cpu").manual_seed(2)
    second_expected = expected[torch.randperm(32, generator=generator)]
    assert torch.equal(fn_a(obs), second_expected)
    assert torch.equal(fn_b(obs), second_expected)
    with pytest.raises(ValueError):
        shuffled_beta_fn(lambda x: torch.ones(x.shape[0] + 1))(obs)
    with pytest.raises(ValueError):
        shuffled_beta_fn(lambda x: torch.full((x.shape[0],), 1.5))(obs)
    with pytest.raises(ValueError):
        shuffled_beta_fn(lambda x: torch.full((x.shape[0],), -0.1))(obs)
    with pytest.raises(ValueError):
        shuffled_beta_fn(predictor, predictor_batch_size=0)


def test_shuffled_rollout_beta_stays_attached_through_all_minibatches(monkeypatch):
    import mario_ppo.ppo_adaptive as adaptive

    torch.manual_seed(19)
    model = _TinyAC()
    batch = _rollout(model, n=32, seed=8)
    seen = []
    calls = []

    def predictor(obs):
        calls.append(obs.detach().clone())
        return torch.sigmoid(obs[:, 0])

    beta_fn = shuffled_beta_fn(predictor, seed=23, predictor_batch_size=7)
    original_loss = adaptive.adaptive_ppo_loss

    def record_loss(new_logp, entropy, values, mb, cfg, beta_per_sample=None):
        seen.append((mb["obs"].detach().clone(), beta_per_sample.detach().clone()))
        return original_loss(new_logp, entropy, values, mb, cfg, beta_per_sample)

    monkeypatch.setattr(adaptive, "adaptive_ppo_loss", record_loss)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    cfg = _cfg(update_epochs=3, num_minibatches=4)
    torch.manual_seed(123)
    stats = adaptive_ppo_update(model, optimizer, batch, cfg, beta_fn=beta_fn)

    assert stats["minibatch_updates"] == 12
    assert len(calls) == 5  # ceil(32 / 7): one pass over this rollout, not once per minibatch/epoch
    assert sum(len(chunk) for chunk in calls) == len(batch["obs"])
    assert len(seen) == 12
    beta_for_obs = {}
    for obs_mb, beta_mb in seen[:4]:
        for obs_row, beta in zip(obs_mb, beta_mb):
            key = obs_row.cpu().numpy().tobytes()
            assert key not in beta_for_obs
            beta_for_obs[key] = float(beta)
    assert len(beta_for_obs) == 32
    for epoch in range(3):
        recovered = {}
        for obs_mb, beta_mb in seen[epoch * 4:(epoch + 1) * 4]:
            for obs_row, beta in zip(obs_mb, beta_mb):
                recovered[obs_row.cpu().numpy().tobytes()] = float(beta)
        assert recovered == beta_for_obs
    original_u = torch.sigmoid(batch["obs"][:, 0])
    expected_marginal = beta_from_u(original_u).sort().values
    actual_marginal = torch.tensor(list(beta_for_obs.values())).sort().values
    assert torch.allclose(actual_marginal, expected_marginal, atol=1e-7, rtol=0)
    assert all(math.isfinite(value) for value in stats.values())


def test_branch_aux_targets_D_vs_D_cv_and_prior_weighting():
    states = [_state("S1")]
    branches = []
    for seed, flags in enumerate(([1, 0, 0, 0, 0, 0, 0],
                                  [1, 0, 0, 0, 0, 0, 0],
                                  [0, 1, 0, 0, 0, 0, 0]), start=1):
        branches += _complete("S1", seed, flags)
    # Hàng trùng y hệt không được tính thêm bộ.
    branches.append(_branch("S1", 1, 0, 1))

    t_cv = branch_aux_targets(states, branches, weight_metric="D_cv", prior_strength=2.0)
    assert t_cv["state_ids"] == ["S1"]
    assert t_cv["sets"].tolist() == [3]
    assert t_cv["target_probs"][0].tolist() == pytest.approx([2 / 3, 1 / 3, 0, 0, 0, 0, 0], abs=1e-6)
    assert t_cv["D"][0].item() == pytest.approx(2 / 3, abs=1e-6)
    assert t_cv["D_cv"][0].item() == pytest.approx(5 / 18, abs=1e-6)
    assert t_cv["weights"][0].item() == pytest.approx(3 / 5 * 5 / 18, abs=1e-6)
    assert not t_cv["target_probs"].requires_grad and not t_cv["weights"].requires_grad
    assert torch.allclose(t_cv["target_probs"].sum(-1), torch.ones(1))

    t_d = branch_aux_targets(states, branches, weight_metric="D", prior_strength=2.0)
    assert t_d["weights"][0].item() == pytest.approx(3 / 5 * 2 / 3, abs=1e-6)
    t_default = branch_aux_targets(states, branches, prior_strength=2.0)
    assert t_default["weights"].tolist() == pytest.approx(t_d["weights"].tolist(), abs=1e-7)
    t_no_prior = branch_aux_targets(states, branches, weight_metric="D", prior_strength=0.0)
    assert t_no_prior["weights"][0].item() == pytest.approx(2 / 3, abs=1e-6)

    with pytest.raises(ValueError):
        branch_aux_targets(states, branches, min_sets=0)
    with pytest.raises(ValueError):
        branch_aux_targets(states, branches, prior_strength=-1)
    with pytest.raises(ValueError):
        branch_aux_targets(states, branches, weight_metric="bad")
    with pytest.raises(ValueError):
        branch_aux_targets(states, branches, action_count=1)
    with pytest.raises(ValueError):
        branch_aux_targets(states + [_state("S1")], branches)


def test_branch_aux_targets_skipped_reasons_and_bad_rows():
    one = [_state("ONE")]
    one_set = _complete("ONE", 1, [1, 0, 0, 0, 0, 0, 0])
    t = branch_aux_targets(one, one_set, weight_metric="D_cv")
    assert t["state_ids"] == [] and t["skipped"] == {"ONE": "insufficient_sets_for_cv"}
    assert t["target_probs"].shape == (0, 7) and t["weights"].shape == (0,)
    t_d = branch_aux_targets(one, one_set, weight_metric="D")
    assert t_d["state_ids"] == ["ONE"]
    assert t_d["weights"][0].item() == pytest.approx(1 / 3, abs=1e-6)

    incomplete = [_branch("INC", 1, action, 0) for action in range(6)]
    t_inc = branch_aux_targets([_state("INC")], incomplete)
    assert t_inc["skipped"] == {"INC": "no_complete_sets"}

    zeros = _complete("ZERO", 1, [0] * 7) + _complete("ZERO", 2, [0] * 7)
    t_zero = branch_aux_targets([_state("ZERO")], zeros)
    assert t_zero["skipped"] == {"ZERO": "no_positive_q"}

    ones = _complete("ONES", 1, [1] * 7) + _complete("ONES", 2, [1] * 7)
    t_ones = branch_aux_targets([_state("ONES")], ones)
    assert t_ones["skipped"] == {"ONES": "no_action_preference"}

    # Mâu thuẫn ở một hành động loại cả nhóm (state_id, continuation_seed).
    conflict = _complete("CON", 1, [1, 0, 0, 0, 0, 0, 0])
    conflict.append(_branch("CON", 1, 0, 0))
    conflict += _complete("CON", 2, [0, 1, 0, 0, 0, 0, 0])
    t_con = branch_aux_targets([_state("CON")], conflict, weight_metric="D")
    assert t_con["state_ids"] == ["CON"] and t_con["sets"].tolist() == [1]
    assert t_con["target_probs"][0].tolist() == pytest.approx([0, 1, 0, 0, 0, 0, 0])
    conflict_only = _complete("CON2", 1, [1, 0, 0, 0, 0, 0, 0])
    conflict_only.append(_branch("CON2", 1, 0, 0))
    assert branch_aux_targets([_state("CON2")], conflict_only)["skipped"] == {
        "CON2": "no_complete_sets"}

    # Hàng không hợp lệ, sai hash, action/flag sai, seed hỏng đều bị bỏ.
    bad = _complete("BAD", 1, [1, 0, 0, 0, 0, 0, 0])
    bad += [
        _branch("BAD", 1, 0, 1, valid=0),
        _branch("BAD", 1, 1, 0, stop_reason="interrupted"),
        _branch("BAD", 1, 2, 0, obs_hash="wrong"),
        _branch("BAD", 1, 7, 0),
        _branch("BAD", 1, 3, 2),
        _branch("BAD", "x", 4, 0),
    ]
    # Bộ seed=1 vẫn đủ 7 hành động nhờ các hành động hợp lệ ở trên; hàng lỗi không tạo bộ mới.
    t_bad = branch_aux_targets([_state("BAD")], bad, weight_metric="D")
    assert t_bad["state_ids"] == ["BAD"] and t_bad["sets"].tolist() == [1]
    only_bad = [
        _branch("BAD2", 1, action, 0, valid=0) for action in range(7)
    ] + [_branch("BAD2", 2, action, 0, obs_hash="wrong") for action in range(7)]
    assert branch_aux_targets([_state("BAD2")], only_bad)["skipped"] == {
        "BAD2": "no_complete_sets"}

    not_reached = [_state("NR", status="not_reached")]
    assert branch_aux_targets(not_reached, _complete("NR", 1, [1, 0, 0, 0, 0, 0, 0]))["skipped"] == {}

    states = [_state("S2"), _state("S1")]
    branches = (_complete("S2", 1, [0, 1, 0, 0, 0, 0, 0])
                + _complete("S1", 1, [1, 0, 0, 0, 0, 0, 0]))
    t_order = branch_aux_targets(states, branches, weight_metric="D")
    assert t_order["state_ids"] == ["S1", "S2"]


def test_branch_aux_targets_real_pilot_and_demo():
    states = _read_csv(PILOT / "states.csv")
    branches = _read_csv(PILOT / "branches.csv")
    train_states = [row for row in states
                    if row["split"] in ("pilot", "train", "discovery")
                    and row["checkpoint"] not in ("B22", "B33")]
    train_ids = {row["state_id"] for row in train_states}
    train_branches = [row for row in branches if row["state_id"] in train_ids]
    t_default_d = branch_aux_targets(train_states, train_branches)
    assert t_default_d["state_ids"] == [
        "B11-6203-1", "C11-6201-1", "C11-6201-2", "C11-6202-1",
        "C11-6202-2", "C11-6203-2", "C33-6201-1"]
    assert t_default_d["sets"].tolist() == [5] * 7
    assert t_default_d["D"].tolist() == pytest.approx(
        [0.2, 0.2, 0.6, 0.4, 0.4, 0.8, 0.2], abs=1e-6)
    assert t_default_d["weights"].tolist() == pytest.approx(
        [1 / 7, 1 / 7, 3 / 7, 2 / 7, 2 / 7, 4 / 7, 1 / 7], abs=1e-6)
    assert not any(str(sid).startswith("B22") for sid in t_default_d["state_ids"])
    assert torch.allclose(t_default_d["target_probs"].sum(-1), torch.ones(7), atol=1e-6)
    t_cv = branch_aux_targets(train_states, train_branches, weight_metric="D_cv")
    assert t_cv["state_ids"] == ["C11-6201-2", "C11-6202-1", "C11-6202-2", "C11-6203-2"]
    assert t_cv["sets"].tolist() == [5] * 4
    assert t_cv["D_cv"].tolist() == pytest.approx([0.4, 4 / 15, 0.4, 0.8], abs=1e-6)
    assert t_cv["weights"].tolist() == pytest.approx([2 / 7, 4 / 21, 2 / 7, 4 / 7], abs=1e-6)

    all_d = branch_aux_targets(states, branches)
    assert all_d["state_ids"] == [
        "B11-6203-1", "B22-6201-2", "B22-6202-2", "B22-6203-1", "B22-6203-2",
        "C11-6201-1", "C11-6201-2", "C11-6202-1", "C11-6202-2",
        "C11-6203-2", "C33-6201-1"]
    b22_states = [row for row in states if row["checkpoint"] == "B22"]
    b22_ids = {row["state_id"] for row in b22_states}
    b22_branches = [row for row in branches if row["state_id"] in b22_ids]
    t_b22 = branch_aux_targets(b22_states, b22_branches, weight_metric="D_cv")
    assert t_b22["state_ids"] == ["B22-6201-2", "B22-6203-1", "B22-6203-2"]
    assert t_b22["weights"].tolist() == pytest.approx(
        [2 / 7, 0.690476, 0.357143], abs=1e-5)
    assert t_b22["skipped"]["B22-6201-1"] == "no_action_preference"
    t_b22_d = branch_aux_targets(b22_states, b22_branches)
    assert t_b22_d["state_ids"] == [
        "B22-6201-2", "B22-6202-2", "B22-6203-1", "B22-6203-2"]

    demo_states = _read_csv(DEMO / "states.csv")
    demo_branches = _read_csv(DEMO / "branches.csv")
    t_demo_cv = branch_aux_targets(demo_states, demo_branches, weight_metric="D_cv")
    assert t_demo_cv["state_ids"] == []
    assert set(t_demo_cv["skipped"].values()) == {"no_action_preference"}
    t_demo_d = branch_aux_targets(demo_states, demo_branches, weight_metric="D")
    assert t_demo_d["state_ids"] == ["B11-01", "Chi-02", "Chi-21"]
    assert t_demo_d["weights"].tolist() == pytest.approx([1 / 7, 1 / 7, 1 / 7], abs=1e-6)


def test_branch_aux_targets_wave1_primary_D_and_secondary_D_cv():
    train_states = _read_csv(WAVE1 / "train" / "states.csv")
    train_branches = _read_csv(WAVE1 / "train" / "branches.csv")
    t_d = branch_aux_targets(train_states, train_branches, min_sets=5)
    assert len(t_d["state_ids"]) == 34
    assert t_d["state_ids"][0] == "B11-50003-1" and t_d["state_ids"][-1] == "C33-50008-2"
    assert t_d["sets"].tolist() == [5] * 34
    assert sum(float(value) >= 0.5 - 1e-9 for value in t_d["D"]) == 14
    assert float(t_d["weights"].sum()) == pytest.approx(11.857142, abs=1e-5)
    assert len(t_d["skipped"]) == 82
    assert all(value in ("no_positive_q", "no_action_preference")
               for value in t_d["skipped"].values())
    assert not any(str(sid).startswith(("B22", "B33")) for sid in t_d["state_ids"])
    t_cv = branch_aux_targets(train_states, train_branches, min_sets=5, weight_metric="D_cv")
    assert len(t_cv["state_ids"]) == 17
    assert set(t_cv["state_ids"]) <= set(t_d["state_ids"])
    assert len(t_cv["skipped"]) == 99
    assert float(t_cv["weights"].sum()) == pytest.approx(8.288095, abs=1e-5)
    too_few = branch_aux_targets(train_states, train_branches, min_sets=6)
    assert too_few["state_ids"] == []
    assert set(too_few["skipped"].values()) == {"fewer_than_min_sets"}

    val_states = _read_csv(WAVE1 / "validation" / "states.csv")
    val_branches = _read_csv(WAVE1 / "validation" / "branches.csv")
    t_val_d = branch_aux_targets(val_states, val_branches, min_sets=10)
    assert len(t_val_d["state_ids"]) == 10
    assert t_val_d["sets"].tolist() == [10] * 10
    assert sum(float(value) >= 0.5 - 1e-9 for value in t_val_d["D"]) == 6
    assert float(t_val_d["weights"].sum()) == pytest.approx(4.583333, abs=1e-5)
    t_val_cv = branch_aux_targets(val_states, val_branches, min_sets=10, weight_metric="D_cv")
    assert len(t_val_cv["state_ids"]) == 7
    assert float(t_val_cv["weights"].sum()) == pytest.approx(3.965277, abs=1e-5)


def test_select_aux_targets_strategies_and_errors():
    targets = {
        "state_ids": ["D", "B", "A", "C"],
        "weights": torch.tensor([0.5, 0.4, 0.1, 0.0]),
    }
    assert select_aux_targets(targets, 2, strategy="targeted").tolist() == [0, 1]
    tied = {"state_ids": ["B", "A"], "weights": torch.tensor([0.5, 0.5])}
    assert select_aux_targets(tied, 2, strategy="targeted").tolist() == [1, 0]
    assert select_aux_targets(targets, 0, strategy="targeted").tolist() == []
    r1 = select_aux_targets(targets, 2, strategy="random", seed=7)
    r2 = select_aux_targets(targets, 2, strategy="random", seed=7)
    assert torch.equal(r1, r2) and r1.shape == (2,) and r1.dtype == torch.long
    assert len(set(r1.tolist())) == 2 and set(r1.tolist()) <= {0, 1, 2, 3}
    w1 = select_aux_targets(targets, 2, strategy="weighted", seed=3)
    w2 = select_aux_targets(targets, 2, strategy="weighted", seed=3)
    assert torch.equal(w1, w2) and len(set(w1.tolist())) == 2
    assert set(w1.tolist()) <= {0, 1, 2}
    few = {"state_ids": ["A", "B", "C"], "weights": torch.tensor([0.0, 1.0, 0.0])}
    assert select_aux_targets(few, 1, strategy="weighted").tolist() == [1]
    with pytest.raises(ValueError):
        select_aux_targets(few, 2, strategy="weighted")
    for bad_k in (-1, 5):
        with pytest.raises(ValueError):
            select_aux_targets(targets, bad_k)
    with pytest.raises(ValueError):
        select_aux_targets(targets, 1, strategy="bad")
    with pytest.raises(ValueError):
        select_aux_targets({"state_ids": ["A"], "weights": torch.tensor([0.0])}, 1,
                           strategy="weighted")
    with pytest.raises(ValueError):
        select_aux_targets({"state_ids": ["A"], "weights": torch.tensor([float("nan")])}, 1,
                           strategy="weighted")


def test_aux_batch_from_targets_obs_and_features():
    targets = {
        "state_ids": ["A", "B", "C"],
        "target_probs": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        "weights": torch.tensor([0.2, 0.3, 0.5]),
    }
    obs_map = {
        "A": np.ones((1, 2, 2), dtype=np.uint8),
        "B": np.zeros((1, 2, 2), dtype=np.uint8),
        "C": np.full((1, 2, 2), 7, dtype=np.uint8),
    }
    batch = aux_batch_from_targets(targets, obs_map, indices=torch.tensor([2, 0]), kind="obs")
    assert set(batch) == {"obs", "target_probs", "weights"}
    assert batch["obs"].shape == (2, 1, 2, 2) and batch["obs"].dtype == torch.uint8
    assert batch["target_probs"].tolist() == [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    assert batch["weights"].tolist() == pytest.approx([0.5, 0.2])

    feature_map = {sid: np.full(4, i + 1, dtype=np.float64)
                   for i, sid in enumerate(["A", "B", "C"])}
    fb = aux_batch_from_targets(targets, feature_map, kind="features")
    assert set(fb) == {"features", "target_probs", "weights"}
    assert fb["features"].shape == (3, 4) and fb["features"].dtype == torch.float32
    assert fb["features"][0].tolist() == pytest.approx([1, 1, 1, 1])
    with pytest.raises(ValueError):
        aux_batch_from_targets(targets, obs_map, kind="bad")
    with pytest.raises(ValueError):
        aux_batch_from_targets(targets, obs_map, indices=[])
    with pytest.raises(ValueError):
        aux_batch_from_targets(targets, {"A": obs_map["A"]})


def test_adaptive_update_features_aux_only_updates_policy():
    torch.manual_seed(0)
    model = _TinyFeatureAC(feat_dim=8)
    batch = _rollout(model, n=32, seed=3)
    features = torch.randn(12, 8, requires_grad=True)
    target = torch.softmax(torch.randn(12, 3), dim=-1)
    weights = torch.rand(12) + 0.1
    aux_batch = dict(features=features, target_probs=target, weights=weights)
    cfg = _cfg(update_epochs=1, num_minibatches=1, aux_coef=0.5, aux_batch_size=12,
               aux_seed=0, max_grad_norm=1e9)
    model_zero, model_aux = _clone_model(model), _clone_model(model)
    opt_zero = torch.optim.SGD(model_zero.parameters(), lr=0.1)
    opt_aux = torch.optim.SGD(model_aux.parameters(), lr=0.1)
    torch.manual_seed(7)
    stats_zero = adaptive_ppo_update(model_zero, opt_zero, batch, cfg, aux_batch=aux_batch,
                                     aux_coef=0.0)
    torch.manual_seed(7)
    stats_aux = adaptive_ppo_update(model_aux, opt_aux, batch, cfg, aux_batch=aux_batch,
                                    aux_coef=0.5)
    assert "aux_loss" not in stats_zero and "aux_loss" in stats_aux
    assert stats_aux["aux_loss"] > 0
    assert torch.allclose(model_zero.encoder.weight, model_aux.encoder.weight, atol=1e-7)
    assert torch.allclose(model_zero.encoder.bias, model_aux.encoder.bias, atol=1e-7)
    assert any(not torch.allclose(p0, p1) for p0, p1 in
               zip(model_zero.policy.parameters(), model_aux.policy.parameters()))
    assert features.grad is None

    plain = _TinyAC()
    plain_batch = _rollout(plain, n=16, seed=4)
    plain_opt = torch.optim.SGD(plain.parameters(), lr=0.01)
    with pytest.raises(ValueError):
        adaptive_ppo_update(plain, plain_opt, plain_batch, cfg,
                            aux_batch={"obs": torch.zeros(4, 4),
                                       "features": torch.zeros(4, 4),
                                       "target_probs": torch.softmax(torch.randn(4, 3), -1)},
                            aux_coef=0.5)
    with pytest.raises(ValueError):
        adaptive_ppo_update(plain, plain_opt, plain_batch, cfg,
                            aux_batch={"target_probs": torch.softmax(torch.randn(4, 3), -1)},
                            aux_coef=0.5)
    with pytest.raises(ValueError):
        adaptive_ppo_update(plain, plain_opt, plain_batch, cfg,
                            aux_batch={"features": torch.zeros(4, 4),
                                       "target_probs": torch.softmax(torch.randn(4, 3), -1)},
                            aux_coef=0.5)
    with pytest.raises(ValueError):
        adaptive_ppo_update(model, opt_aux, batch, cfg, aux_coef=-0.1)
    with pytest.raises(ValueError):
        adaptive_ppo_update(model, opt_aux, batch, cfg, aux_coef=float("nan"))
