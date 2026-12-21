"""H, D, R, khoảng bất định và luật loại dữ liệu. Không cần giả lập."""
import numpy as np
import pytest

from scripts.ppo_validation import decision_metrics as m
from scripts.ppo_validation.experiment_protocol import PROTOCOL

UNIFORM = np.full(7, 1 / 7)


def branch(action, seed=1, flag=0, **extra):
    return dict(dict(state_id="s", continuation_seed=str(seed), action=str(action), flag=str(flag), end_x="10",
                     steps_left_used="5", prefix_steps="3", elapsed_s="1", stop_reason="flag" if flag else "death",
                     valid="1", obs_hash="h"), **extra)


STATES = [dict(state_id="s", obs_hash="h", status="ok")]


def test_entropy_handles_zero_and_uniform():
    assert m.entropy([1, 0, 0, 0, 0, 0, 0]) == 0
    assert m.entropy(UNIFORM) == pytest.approx(np.log(7))


def test_wilson_known_value_and_edges():
    assert m.wilson(8, 10) == pytest.approx((0.4901625, 0.9433178), abs=1e-6)
    assert m.wilson(0, 3)[0] == 0 and m.wilson(3, 3)[1] == 1


def test_plug_in_and_split_regret():
    y = np.zeros((4, 7))
    y[:, 2] = 1
    assert m.plug_in(y, UNIFORM) == pytest.approx((1, 6 / 7))
    # Hành động được chọn trên nhóm một lại thua trên nhóm hai: giữ giá trị âm.
    other = np.ones((4, 7))
    other[:, 2] = 0
    assert m.split_regret(y, other, UNIFORM) == pytest.approx(-6 / 7)


def test_split_regret_averages_ties():
    assert m.split_regret(np.zeros((2, 7)), np.eye(7), UNIFORM) == pytest.approx(0)


def test_plugin_regret_is_biased_but_cv_is_not():
    # Mọi hành động đều thắng 50%: mất cơ hội thật bằng 0.
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, 2, (5, 7)).astype(float) for _ in range(1500)]
    assert np.mean([m.plug_in(y, UNIFORM)[1] for y in samples]) > .2
    assert abs(np.mean([m.cv_regret(y, UNIFORM) for y in samples])) < .02


def test_mcnemar_exact():
    a, b = np.array([1, 1, 1, 1, 1, 0]), np.array([0, 0, 0, 0, 0, 0])
    assert m.mcnemar(a, b) == (5, 0, pytest.approx(2 / 32))
    assert m.mcnemar(a, a)[2] == 1


def test_cochran_permutation_detects_only_real_difference():
    y = np.zeros((10, 7), int)
    y[:, 3] = 1
    assert m.cochran_permutation(y, 2000) < .01
    assert m.cochran_permutation(np.zeros((10, 7), int), 200) == 1


@pytest.mark.parametrize("change, reason", [
    (lambda r: r.pop(), "bộ thiếu hành động [6]"),
    (lambda r: r[0].update(obs_hash="khác"), "obs_hash khác states.csv"),
    (lambda r: r[0].update(stop_reason="interrupted", valid="0"), "nhánh gián đoạn hoặc valid = 0"),
    (lambda r: r.append(branch(0, flag=1)), "bản trùng mâu thuẫn, loại cả bộ"),
])
def test_validation_drops_whole_set(change, reason):
    rows = [branch(a) for a in range(7)]
    change(rows)
    clean, rejected = m.validate(rows, STATES)
    assert not clean.get("s") and reason in {r["reason"] for r in rejected}


def test_validation_keeps_one_of_identical_duplicates():
    clean, rejected = m.validate([branch(a) for a in range(7)] + [branch(0)], STATES)
    assert clean["s"] == {1: [0] * 7} and len(rejected) == 1


def test_analyse_end_to_end_with_synthetic_data(tmp_path):
    """Dữ liệu giả, chỉ kiểm giao diện CSV."""
    states, rows = [], []
    for i in range(4):
        states.append(dict(state_id=f"s{i}", checkpoint="GIA", episode=f"e{i // 2}" if i < 2 else f"e{i}", split="validation",
                           step=5, obs_hash="h", status="ok", **{f"p{a}": 1 / 7 for a in range(7)}))
        rows += [branch(a, seed, int(a == i), state_id=f"s{i}") for seed in (1, 2) for a in range(7)]
    m.write(tmp_path / "states.csv", states)
    m.write(tmp_path / "branches.csv", rows)
    out, summary = m.analyse(tmp_path, PROTOCOL)
    assert [r["D"] for r in out] == [1] * 4 and summary["population"]["important"] == 4
    assert summary["population"]["episodes"] == 3 and (tmp_path / "metrics.csv").exists()


def test_illustration_cases_never_enter_population_statistics(tmp_path):
    states = [dict(state_id=f"s{i}", checkpoint="GIA", episode=f"e{i}", split="demo", step=5, obs_hash="h",
                   **{f"p{a}": 1 / 7 for a in range(7)}) for i in range(4)]
    m.write(tmp_path / "states.csv", states)
    m.write(tmp_path / "branches.csv", [branch(a, state_id=f"s{i}") for i in range(4) for a in range(7)])
    rows, summary = m.analyse(tmp_path, PROTOCOL)
    assert len(rows) == 4 and "population" not in summary


def test_cv_gap_is_not_inflated_by_noise():
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, 2, (5, 7)).astype(float) for _ in range(1500)]
    assert np.mean([m.plug_in(y, UNIFORM)[0] >= .5 for y in samples]) > .5
    assert abs(np.mean([m.cv_gap(y) for y in samples])) < .03
    real = np.zeros((5, 7))
    real[:, 2] = 1
    assert m.cv_gap(real) == 1


def test_label_threshold_survives_floating_point():
    from scripts.ppo_validation.decision_metrics import is_important
    assert .7 - .2 < .5 and is_important(.7 - .2, .5) and not is_important(.4, .5)
