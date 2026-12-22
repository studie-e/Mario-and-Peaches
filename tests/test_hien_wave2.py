from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from mario_ppo import ppo
from scripts.hien_beta_pilot import coefficients, weighted_loss


def cfg():
    return OmegaConf.create(
        {
            "ent_coef": 0.01,
            "clip_coef": 0.2,
            "vf_coef": 0.25,
            "clip_vloss": False,
            "norm_adv": True,
            "update_epochs": 2,
            "num_minibatches": 4,
            "max_grad_norm": 0.5,
            "target_kl": None,
        }
    )


def test_permutation_preserves_values_and_action_rng():
    u = torch.linspace(0, 1, 32, requires_grad=True)
    before = torch.get_rng_state()
    orig = coefficients(u, "adaptive", 711, 1)
    perm = coefficients(u, "shuffled", 711, 1)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(orig.sort().values, perm.sort().values)
    assert not torch.equal(orig, perm)
    assert not orig.requires_grad
    assert orig[0].item() == pytest.approx(0.003) and orig[-1].item() == pytest.approx(
        0.03
    )
    with pytest.raises(ValueError):
        coefficients(torch.tensor([torch.nan]), "adaptive", 711, 1)


def test_entropy_gradient_and_fixed_identity():
    entropy = torch.tensor([0.1, 1.0, 0.8], requires_grad=True)
    v = torch.tensor([0.4, -0.2, 0.1], requires_grad=True)
    logp = torch.tensor([0.2, 0.4, 0.3], requires_grad=True)
    batch = {
        "advantages": torch.arange(3.0),
        "returns": torch.ones(3),
        "old_logp": torch.zeros(3),
    }
    a, _ = ppo.ppo_loss(logp, entropy, v, batch, cfg())
    b, _ = weighted_loss(
        logp, entropy, v, dict(batch, beta=torch.full((3,), 0.01)), cfg()
    )
    assert torch.equal(a, b)
    inputs = (entropy, v, logp)
    assert all(
        torch.equal(x, y)
        for x, y in zip(torch.autograd.grad(a, inputs), torch.autograd.grad(b, inputs))
    )
    beta = torch.tensor([0.003, 0.03, 0.005], requires_grad=True)
    loss, _ = weighted_loss(logp, entropy, v, dict(batch, beta=beta), cfg())
    loss.backward()
    torch.testing.assert_close(entropy.grad, -beta.detach() / 3)
    assert beta.grad is None


def test_updates_match_official_and_keep_minibatch_alignment():
    class Agent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(1, 4)

        def forward(self, x):
            z = self.layer(x)
            return z[:, :3], z[:, 3]

    torch.manual_seed(713)
    base = Agent()
    batch = {
        "obs": torch.arange(16.0).view(16, 1) / 16,
        "actions": torch.arange(16) % 3,
        "returns": torch.randn(16),
        "advantages": torch.randn(16),
        "old_logp": torch.full((16,), -1.0),
    }
    expected = coefficients(batch["obs"][:, 0], "adaptive", 712, 1)

    def run(mode):
        model = deepcopy(base)
        opt = torch.optim.Adam(model.parameters(), lr=0.0001)
        torch.manual_seed(100)
        if mode == "base":
            ppo.ppo_update(model, opt, batch, cfg())
        elif mode == "chi":
            from mario_ppo.ppo_adaptive import adaptive_ppo_update

            adaptive_ppo_update(
                model, opt, batch, cfg(), u_predictor=lambda obs: obs[:, 0]
            )
        else:
            b = expected if mode == "adaptive" else torch.full((16,), 0.01)

            def check(logp, entropy, values, mb, config):
                if mode == "adaptive":
                    torch.testing.assert_close(
                        mb["beta"], 0.003 + 0.027 * mb["obs"][:, 0]
                    )
                return weighted_loss(logp, entropy, values, mb, config)

            with patch.object(ppo, "ppo_loss", check):
                ppo.ppo_update(model, opt, dict(batch, beta=b), cfg())
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    ref = run("base")
    assert torch.equal(ref, run("constant"))
    adaptive = run("adaptive")
    assert not torch.equal(ref, adaptive)
    assert torch.equal(adaptive, run("chi"))


def test_checkpoint_plans_are_disjoint():
    from scripts.hien_wave2_collect import plan
    from scripts.ppo_validation.train_test_sampling import episodes

    seen = {
        row["prefix_seed"]
        for split in ("train", "validation", "test")
        for row in episodes(split)
    }
    for key in ("A11", "A33"):
        rows = plan(key)
        assert len(rows) == 12 and rows == plan(key)
        for row in rows:
            assert row["prefix_seed"] not in seen
            seen.add(row["prefix_seed"])
            a, b = row["marks"]
            assert 400 <= a < 1700 <= b < 2900


def test_external_single_class_is_not_scored():
    from scripts.hien_wave2_results import external_summary

    row = {"label": 0, "episode": "e", "score": 0.9, "entropy": 0.2}
    assert external_summary([row]) == {"n": 1, "positive": 0, "episodes": 1}


def test_paired_ap_bootstrap_preserves_episodes():
    from scripts.hien_wave2_results import external_summary

    rows = [
        {"episode": episode, "label": label, "score": label, "entropy": 1 - label}
        for episode in ("a", "b")
        for label in (0, 1)
    ]
    result = external_summary(rows)["paired_ap"]
    assert result["constant"]["interval"] == (0.5, 0.5)
    assert result["low_entropy"]["interval"] == (0, 0)


def test_reset_breaks_dependence_on_previous_episode_length():
    from scripts.hien_paired_validation import PairedEnvironment

    class Env:
        def reset(self, seed):
            return seed, {}

        def step(self, action):
            return 0, 0, True, False, {"flag_get": action == 2}

    wrapper = PairedEnvironment(Env())
    with torch.random.fork_rng(devices=[]):
        for length in (10, 50):
            wrapper.reset(seed=8102)
            torch.rand(length)
            wrapper.reset(seed=8103)
            sample = torch.rand(8)
            if length == 10:
                first = sample
            else:
                assert torch.equal(first, sample)
            wrapper.step(2)
            assert wrapper.rows[-1] == {"seed": 8103, "flag": True}


def test_paired_report_rejects_mismatched_noop(tmp_path):
    import json

    from scripts.hien_wave2_results import ARMS, SEEDS, check_resets

    rows = []
    for s in SEEDS:
        for arm in ARMS:
            p = tmp_path / "evidence" / str(s) / arm
            p.mkdir(parents=True)
            log = {
                "steps": [8] * 20,
                "x_pos": [30] * 20,
                "flag_rate": 0.5,
                "noop_steps": [2] * 20,
            }
            (p / "validation.json").write_text(json.dumps(log))
            rows.append(
                {
                    "train_seed": s,
                    "arm": arm,
                    "episodes": [
                        {
                            "steps": 8,
                            "x_pos": 30,
                            "seed": 8102 + i,
                            "flag": i < 12,
                            "noop_steps": 2,
                        }
                        for i in range(20)
                    ],
                }
            )
    result = check_resets(rows, tmp_path)
    assert all(r["validation_steps"] == 200 and r["reset_wins"] == 12 for r in result)
    rows[2]["episodes"][1]["noop_steps"] += 1
    with pytest.raises(ValueError, match="NOOP"):
        check_resets(rows, tmp_path)


def test_pilot_rejects_bad_budget_and_unpaired_inputs(tmp_path):
    import json

    from scripts.hien_wave2_results import compare, pilot

    folder = tmp_path / "inputs"
    folder.mkdir()
    arms = []
    for arm, wins in zip(("fixed", "adaptive", "shuffled"), (6, 8, 7)):
        out = folder / arm
        out.mkdir()
        arms.append(
            {
                "arm": arm,
                "wins": wins,
                "flag_rate": wins / 20,
                "seed": 711,
                "validation_seed": 8102,
                "episodes": 20,
                "validation_steps": 200,
                "steps": 8192,
                "updates": 256,
                "train_s": 1,
                "eval_s": 2,
            }
        )
        ev = {
            "steps": [9] * 20,
            "noop_steps": [1] * 20,
            "x_pos": [0] * 20,
            "episodes": 20,
            "seed": 8102,
            "global_step": 512000,
            "flag_rate": wins / 20,
        }
        (out / "validation.json").write_text(json.dumps(ev))
        items = [
            {
                "obs": "obs",
                "actions": "a",
                "multiset": "same",
                "beta_std": 0.002,
                "beta_mean": 0.01,
                "beta_quantiles": [0.003, 0.03],
                "entropy": 0.8,
                "policy_loss": 0.1,
                "value_loss": 0.3,
                "approx_kl": 0.01,
                "clipfrac": 0.1,
                "minibatch_updates": 32,
            }
            for _ in range(8)
        ]
        (out / "updates.json").write_text(json.dumps(items))
    path = folder / "summary.json"
    path.write_text(json.dumps(arms))
    result = compare({711: folder}, tmp_path / "report")
    assert not result["complete"] and result["fixed"]["mean_delta_pp"] == 10
    assert (
        result["shuffled"]["mean_delta_pp"] == 5 and result["validation_steps"] == 600
    )
    arms[0]["steps"] = 4096
    path.write_text(json.dumps(arms))
    with pytest.raises(ValueError, match="budget"):
        pilot(folder, 711)
    arms[0]["steps"] = 8192
    path.write_text(json.dumps(arms))
    items[0]["actions"] = "different"
    (out / "updates.json").write_text(json.dumps(items))
    with pytest.raises(ValueError, match="starting"):
        pilot(folder, 711)
