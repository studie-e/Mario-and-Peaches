"""Nhánh fork không được làm đổi tiến trình cha. Trạng thái lấy đúng mốc x trong bảng của nhóm."""
import os

import pytest


@pytest.mark.skipif(not hasattr(os, "fork"), reason="cần fork")
def test_forked_branch_does_not_touch_parent_and_reports_crash():
    from scripts.ppo_validation.seven_action_branches import in_child, stop_reason
    data = [0]

    def change():
        data[0] = 5
        return data[0]
    assert in_child(change) == 5 and data == [0]
    assert in_child(lambda: os._exit(3)) is None
    assert stop_reason(True, False, dict(flag_get=False, time=0), 9, 10) == "time_up"
    assert stop_reason(True, False, dict(flag_get=False, time=50), 9, 10) == "death"
    assert stop_reason(True, False, dict(flag_get=True, time=50), 9, 10) == "flag"
    assert stop_reason(False, False, dict(flag_get=False, time=50), 10, 10) == "step_limit"


class Walk:
    """Môi trường giả: x tăng theo danh sách cho trước."""
    def __init__(self, xs):
        self.xs, self.i = xs, 0

    def reset(self, seed):
        return [0], dict(x_pos=self.xs[0])

    def step(self, action):
        self.i += 1
        return [0], 0, self.i == len(self.xs) - 1, False, dict(x_pos=self.xs[self.i])


class Still:
    def act(self, obs):
        return 0, 0, 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="mô-đun chỉ chạy trên Linux")
def test_state_is_first_step_past_mark_and_one_jump_over_both_marks_counts_once():
    from scripts.ppo_validation.seven_action_branches import play_prefix
    first = dict(env_seed=1, noops=0, prefix_seed=1, target_x=100.5)
    second = dict(first, target_x=200.5, previous_x=100.5)
    find = lambda spec, xs: play_prefix(Still(), Walk(xs), spec, 50)
    assert find(first, [40, 100, 101, 300, 301])[1:] == (3, dict(x_pos=101))
    assert find(second, [40, 101, 200, 201, 300])[1:] == (4, dict(x_pos=201))
    assert find(second, [40, 100, 250, 300]) == "same_step"
    assert find(second, [40, 101, 150, 160]) == "not_reached"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="mô-đun chỉ chạy trên Linux")
def test_marks_come_from_team_table_and_old_output_is_refused(tmp_path):
    from scripts.ppo_validation import seven_action_branches as sab
    from scripts.ppo_validation.train_test_sampling import episodes
    for split, seed in (("train", 50000), ("validation", 60000), ("test", 70000)):
        rows = episodes(split)
        specs = list(sab.sampled_specs(rows, split))
        assert [s["target_x"] for s in specs] == [m for r in rows for m in r["marks"]] and specs[0]["prefix_seed"] == seed
    sab.write_rows(tmp_path / "states.csv", ["state_id", "target_x", "status"],
                   [dict(state_id=specs[0]["state_id"], target_x=999, status="ok")])
    with pytest.raises(ValueError, match="notebook cũ"):
        sab.collect(specs, [1], tmp_path, 10, 1)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="mô-đun chỉ chạy trên Linux")
def test_original_validation_seeds_are_kept_separately(tmp_path):
    from scripts.ppo_validation import seven_action_branches as sab
    rows = [dict(state_id="a", continuation_seed=s, action=0) for s in (4201, 4205, 4206)]
    sab.write_rows(tmp_path / "branches.csv", sab.BRANCH_FIELDS, rows)
    sab.keep_original(tmp_path, range(4201, 4206))
    assert [r["continuation_seed"] for r in sab.read_rows(tmp_path / "branches_original.csv")] == ["4201", "4205"]
