"""Bản bổ sung giao thức theo mục 6.1 và kiểm rò rỉ. Dữ liệu trong tệp này là giả, trừ bảng 100 lượt."""
from collections import Counter
import shutil

import numpy as np
import pytest

from scripts.ppo_validation import check_splits as cs
from scripts.ppo_validation.decision_metrics import write
from scripts.ppo_validation.experiment_protocol import PROTOCOL, ROOT
from scripts.ppo_validation.train_test_sampling import NAMES, SUPPLEMENT, episodes, load_supplement, lock

SEEDS = {"train": range(4301, 4306), "validation": range(4201, 4211), "test": range(4401, 4411)}


def test_locked_supplement_matches_code_and_cannot_be_overwritten():
    assert load_supplement(ROOT)["label"]["primary"] == PROTOCOL["metrics"]["important_state"]
    with pytest.raises(FileExistsError):
        lock(ROOT)


def test_supplement_rejects_a_changed_table(root, monkeypatch):
    changed = root / "table.csv"
    changed.write_text(cs.episodes.__globals__["TABLE"].read_text().replace("50000", "50099"))
    monkeypatch.setitem(cs.episodes.__globals__, "TABLE", changed)
    with pytest.raises(ValueError, match="table"):
        load_supplement(ROOT)


def test_team_table_follows_section_6_1_and_locked_protocol():
    share = {"train": {"B11": 20, "C11": 20, "C33": 20}, "validation": {"B11": 4, "C11": 4, "C33": 4},
             "test": {"B11": 7, "C11": 7, "C33": 7, "B33": 7}}
    for split, counts in share.items():
        rows, plan = episodes(split), SUPPLEMENT["samples"][split]
        low, high = PROTOCOL["splits"][NAMES[split]]["prefix_seeds"]
        assert Counter(r["checkpoint"] for r in rows) == counts and len(rows) == plan["episodes"]
        for r in rows:
            assert low <= r["prefix_seed"] <= high and r["seeds"] + r["extra_seeds"] == list(SEEDS[split])
            rng = np.random.default_rng([r["prefix_seed"], 1])
            assert r["marks"] == pytest.approx([rng.uniform(400, 1700), rng.uniform(1700, 2900)])
        assert plan["max_branches"] == len(rows) * 2 * 7 * len(SEEDS[split])
        assert plan["min_sets"] == len(SEEDS[split])
    sample = PROTOCOL["validation_sample"]
    assert [r["prefix_seed"] for r in episodes("validation")] == sample["prefix_seeds"]
    assert all(r["seeds"] == sample["continuation_seeds"] for r in episodes("validation"))


@pytest.mark.parametrize("split,n", [("train", 3), ("test", 2), ("train", 7)])
def test_parts_cover_each_episode_once(split, n):
    assert sum((episodes(split, (k, n)) for k in range(1, n + 1)), []) == episodes(split)
    with pytest.raises(ValueError):
        episodes(split, (n + 1, n))


def folder(path, items, seeds=None):
    """items: (state_id, checkpoint, prefix_seed, split, obs_hash, hành động luôn thắng hoặc None)."""
    path.mkdir()
    write(path / "states.csv", [dict(state_id=i, checkpoint=c, episode=1, prefix_seed=s, split=k, step=5, obs_hash=h,
                                     **{f"p{a}": 1 / 7 for a in range(7)}) for i, c, s, k, h, _ in items])
    write(path / "branches.csv", [dict(state_id=i, continuation_seed=seed, action=a, flag=int(a == win), end_x=1,
                                       steps_left_used=1, prefix_steps=4, elapsed_s=1, stop_reason="x", valid=1, obs_hash=h)
                                  for i, _, _, k, h, win in items for seed in seeds or SEEDS.get(k, (1, 2)) for a in range(7)])
    return path


@pytest.fixture
def root(tmp_path):
    for name in ("protocol.json", "protocol_supplement.json"):
        shutil.copy(ROOT / name, tmp_path)
    return tmp_path


def test_pilot_stays_apart_duplicates_go_to_earlier_split_and_test_is_blind(root):
    pilot = folder(root / "pilot", [("p1", "B11", 6201, "pilot", "same", 2), ("p2", "B22", 6201, "holdout", "b", None),
                                    ("d", "Chi", 2026, "demo", "z", 1)])
    train = folder(root / "train", [("t1", "C11", 50001, "train", "same", 3), ("t2", "C11", 50001, "discovery", "c", None)],
                   SEEDS["train"])
    test = folder(root / "test", [("x1", "B33", 70003, "test", "same", 3), ("x2", "B33", 70003, "test", "e", 3)])
    rows, summary, excluded = cs.run([pilot, train, test], root / "out", root)
    assert {r["state_id"]: r["split"] for r in rows} == {"p1": "pilot", "p2": "pilot_holdout", "t1": "train", "t2": "train"}
    reasons = {e["state_id"]: e["reason"] for e in excluded}
    assert reasons == {"x1": "cùng ảnh với tập train", "d": "ca minh họa"}
    counts = {s["split"]: (s["important"], s["other"], s["enough"]) for s in summary}
    assert counts["train"] == (1, 1, 0) and counts["pilot"] == (1, 0, "") and "test" not in counts
    rows, summary, _ = cs.run([pilot, train, test], root / "out", root, open_test=True)
    assert [r["state_id"] for r in rows if r["split"] == "test"] == ["x2"]
    with pytest.raises(FileExistsError):
        cs.run([pilot, train, test], root / "out", root, open_test=True)


def test_validation_needs_ten_sets(root):
    data = folder(root / "v", [("v1", "B11", 60000, "validation", "a", 1)], range(4201, 4206))
    rows, _, excluded = cs.run([data], root / "out", root)
    assert not rows and excluded[0]["reason"].startswith("mới có 5/10")


@pytest.mark.parametrize("item,seeds,message", [
    (("s", "B11", 50000, "validation", "a", None), None, "không thuộc tập"),
    (("s", "C33", 50000, "train", "a", None), None, "không thuộc tập"),
    (("s", "B11", 50000, "train", "a", None), [4101], "ngoài bảng"),
])
def test_data_outside_the_team_table_is_rejected(root, item, seeds, message):
    with pytest.raises(ValueError, match=message):
        cs.run([folder(root / "a", [item], seeds)], root / "out", root)
