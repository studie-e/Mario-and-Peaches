"""Bản bổ sung giao thức và kiểm rò rỉ. Dữ liệu trong tệp này là giả."""
import shutil

import pytest

from scripts.ppo_validation import check_splits as cs
from scripts.ppo_validation.decision_metrics import write
from scripts.ppo_validation.experiment_protocol import PROTOCOL, ROOT
from scripts.ppo_validation.train_test_sampling import SUPPLEMENT, load_supplement, lock, sample


def test_locked_supplement_matches_code_and_cannot_be_overwritten():
    assert load_supplement(ROOT)["label"]["primary"] == "D_cv >= 0.5"
    with pytest.raises(FileExistsError):
        lock(ROOT)


def test_samples_stay_inside_locked_ranges_and_seeds_are_disjoint():
    ranges = {"train": "discovery", "test": "final"}
    for split, name in ranges.items():
        low, high = PROTOCOL["splits"][name]["prefix_seeds"]
        for batch in range(SUPPLEMENT["samples"][split]["max_batches"]):
            s = sample(SUPPLEMENT, split, batch)
            assert low <= s["prefix_seeds"][0] and s["prefix_seeds"][-1] <= high
            assert set(s["checkpoint_order"]) <= set(PROTOCOL["splits"][name]["checkpoints"])
    assert "B33" not in SUPPLEMENT["samples"]["train"]["checkpoint_order"]
    batches = [set(sample(SUPPLEMENT, "train", b)["prefix_seeds"]) for b in range(4)]
    assert len(set().union(*batches)) == 96
    with pytest.raises(ValueError):
        sample(SUPPLEMENT, "test", 1)
    seeds = [set(SUPPLEMENT["samples"][k]["continuation_seeds"]) for k in ("train", "test")]
    seeds += [set(PROTOCOL["validation_sample"]["continuation_seeds"]), set(SUPPLEMENT["pilot"]["continuation_seeds"])]
    assert sum(map(len, seeds)) == len(set().union(*seeds))
    for s in SUPPLEMENT["samples"].values():
        assert s["branches_per_batch"] == s["episodes_per_batch"] * 2 * 7 * len(s["continuation_seeds"])


def folder(path, items):
    """items: (state_id, checkpoint, prefix_seed, split, obs_hash, hành động luôn thắng hoặc None)."""
    path.mkdir()
    write(path / "states.csv", [dict(state_id=i, checkpoint=c, episode=1, prefix_seed=s, split=k, step=5, obs_hash=h,
                                     **{f"p{a}": 1 / 7 for a in range(7)}) for i, c, s, k, h, _ in items])
    write(path / "branches.csv", [dict(state_id=i, continuation_seed=seed, action=a, flag=int(a == win), end_x=1,
                                       steps_left_used=1, prefix_steps=4, elapsed_s=1, stop_reason="x", valid=1, obs_hash=h)
                                  for i, _, _, _, h, win in items for seed in (1, 2) for a in range(7)])
    return path


@pytest.fixture
def root(tmp_path):
    for name in ("protocol.json", "protocol_supplement.json"):
        shutil.copy(ROOT / name, tmp_path)
    return tmp_path


def test_pilot_mapping_leak_removal_and_blind_test(root):
    pilot = folder(root / "pilot", [("p1", "B11", 6201, "pilot", "a", 2), ("p2", "B22", 6201, "holdout", "b", None),
                                    ("d", "Chi", 2026, "demo", "z", 1)])
    train = folder(root / "train", [("t1", "C11", 50001, "train", "same", 3), ("t2", "C11", 50001, "train", "c", None)])
    test = folder(root / "test", [("x1", "B33", 70003, "test", "same", 3)])
    rows, summary, excluded = cs.run([pilot, train, test], root / "out", root)
    assert {r["state_id"]: r["split"] for r in rows} == {"p1": "train", "p2": "external", "t2": "train"}
    reasons = {e["state_id"]: e["reason"] for e in excluded}
    assert reasons["t1"] == "cùng ảnh với tập test" and reasons["d"] == "ca minh họa"
    counts = {s["split"]: (s["important"], s["other"], s["enough"]) for s in summary}
    assert counts["train"] == (1, 1, 0) and "test" not in counts
    rows, summary, _ = cs.run([pilot, train, test], root / "out", root, open_test=True)
    assert "test" in {s["split"] for s in summary}
    with pytest.raises(FileExistsError):
        cs.run([pilot, train, test], root / "out", root, open_test=True)


def test_one_episode_cannot_be_in_two_splits(root):
    a = folder(root / "a", [("s1", "B11", 50000, "train", "a", None)])
    b = folder(root / "b", [("s2", "B11", 50000, "validation", "b", None)])
    with pytest.raises(ValueError, match="hai tập"):
        cs.run([a, b], root / "out", root)
