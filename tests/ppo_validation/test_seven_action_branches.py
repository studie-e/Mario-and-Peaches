"""Nhánh fork không được làm đổi tiến trình cha."""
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
