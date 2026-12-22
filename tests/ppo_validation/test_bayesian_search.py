"""Gaussian Process, điểm khởi đầu, khóa lựa chọn và đồng hồ phiên Kaggle. Không train."""
import json

import numpy as np
import pytest

from scripts.ppo_validation import bayesian_search as bo
from scripts.ppo_validation.experiment_protocol import PROTOCOL

S = PROTOCOL["search"]


def test_search_points_are_fixed_inside_space_and_cover_quadrants():
    init, rand = bo.initial_configs(S), bo.random_configs(S)
    assert init == bo.initial_configs(S) and len(init) == S["n_init"] and len(rand) == S["n_adaptive"]
    assert init[0] == S["baseline"]
    for c in init + rand:
        assert all(S["space"][k][0] <= c[k] <= S["space"][k][1] for k in (bo.LR, bo.BETA))
    assert len({tuple(v > .5 for v in bo.to_unit(c, S["space"])) for c in init[1:]}) == 4


def synthetic(config, peak=(.3, .7)):
    u = np.array(bo.to_unit(config, S["space"]))
    return float(np.exp(-((u - peak) ** 2).sum() / .08))


def test_bayes_moves_towards_a_known_peak_and_is_deterministic():
    trials = [dict(name=str(i), config=c, objective=synthetic(c)) for i, c in enumerate(bo.initial_configs(S))]
    first = bo.propose(trials, S)
    assert first == bo.propose(trials, S)
    for i in range(8):
        c = bo.propose(trials, S)[0]
        trials.append(dict(name=f"b{i}", config=c, objective=synthetic(c)))
    assert bo.recommend(trials, S)["observed"] > .85


def test_flat_objective_still_gives_a_valid_proposal():
    trials = [dict(name=str(i), config=c, objective=0.0) for i, c in enumerate(bo.initial_configs(S))]
    c, info = bo.propose(trials, S)
    assert np.isfinite(info["expected_improvement"]) and all(np.isfinite(v) for v in c.values())


def fake_trial(root, name, stage, index, config, objective, **extra):
    folder = root / "trials" / name
    folder.mkdir(parents=True)
    (folder / "trial.json").write_text(json.dumps(dict(
        name=name, stage=stage, index=index, config=config, objective=objective, train_seed=1000 + index,
        evals=[dict(seed=1, wins=round(20 * objective), episodes=20)], train_steps=10, eval_steps=5, seconds=3600,
        sps=80, kl_mean=.01, entropy_last=.5, stall_rate=.1, **extra)))


def test_choice_is_locked_and_report_names_missing_trials(tmp_path):
    bo.report(tmp_path, PROTOCOL)
    assert "Chưa đủ lượt tìm" in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Chưa đủ"):
        bo.choose(tmp_path, PROTOCOL)
    for stage, configs in (("init", bo.initial_configs(S)), ("bayes", bo.random_configs(S)), ("random", bo.random_configs(S))):
        for j, c in enumerate(configs):
            fake_trial(tmp_path, f"{stage}-{j}", stage, j, c, synthetic(c))
    chosen = bo.choose(tmp_path, PROTOCOL)
    assert chosen["bayes"]["config"] == chosen["random"]["config"]  # hai nhánh cùng dữ liệu thì cùng lựa chọn
    locked = json.loads((tmp_path / "chosen.json").read_text())
    locked["random"]["config"] = S["baseline"]
    (tmp_path / "chosen.json").write_text(json.dumps(locked))
    with pytest.raises(ValueError, match="chosen.json"):
        bo.choose(tmp_path, PROTOCOL)


def test_baseline_and_random_can_be_locked_before_bayes_finishes(tmp_path):
    for stage, configs in (("init", bo.initial_configs(S)), ("random", bo.random_configs(S))):
        for j, c in enumerate(configs):
            fake_trial(tmp_path, f"{stage}-{j}", stage, j, c, synthetic(c))
    with pytest.raises(ValueError, match="bayes 0/5"):
        bo.choose(tmp_path, PROTOCOL)
    early = bo.choose(tmp_path, PROTOCOL, ["random", "baseline"])
    assert list(early) == ["baseline", "random"]
    assert set(json.loads((tmp_path / "chosen.json").read_text())) == {"baseline", "random"}
    for j, c in enumerate(bo.initial_configs(S)):  # bayes xong sau, khóa thêm mà không đổi nhánh đã khóa
        fake_trial(tmp_path, f"bayes-{j}", "bayes", j, c, synthetic(c))
    full = bo.choose(tmp_path, PROTOCOL)
    assert {a: full[a]["config"] for a in early} == {a: early[a]["config"] for a in early}
    assert set(json.loads((tmp_path / "chosen.json").read_text())) == {"baseline", "bayes", "random"}


def test_clock_refuses_a_trial_that_cannot_finish():
    assert bo.Clock(11.5).allows(S["trial_steps"])
    assert not bo.Clock(1).allows(S["trial_steps"])
