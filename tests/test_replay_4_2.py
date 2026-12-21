"""Kiểm tra cách tính phần thưởng trên quỹ đạo đã lưu."""
import pytest

from scripts.compare_4_2_rewards import score


def trace(positions, flag=False):
    for step, x in enumerate(positions, 1):
        won = int(flag and step == len(positions))
        yield dict(step=step, x=x, reward=0, flag=won, terminated=won, truncated=0)


def test_cap_only_limits_progress_and_discount_starts_at_anchor():
    rows = list(score(trace([2699, 2700, 3159, 3165, 3159, 3165, 3166], flag=True)))
    # Các bước nhảy trên 64 pixel chỉ thay đổi kỷ lục thật.
    assert rows[2]["progress_B"] == 0
    assert rows[3]["progress_B"] == pytest.approx(0.06)
    assert rows[3]["progress_C"] == pytest.approx(0.02)
    assert rows[5]["progress_B"] == rows[5]["progress_C"] == 0
    assert rows[-1]["total_C"] == pytest.approx(10.03)
    assert rows[-1]["discounted_A"] == pytest.approx(10 * 0.99**5)
    assert rows[-1]["discounted_C"] == pytest.approx(0.01 + 0.02 * 0.99**2 + 10 * 0.99**5)


def test_replay_cut_uses_real_progress_beyond_cap():
    rows = list(score(trace([3161] * 150 + [3162] * 152)))
    assert len(rows) == 301
    assert rows[30]["stall_penalty"] == 0
    assert rows[31]["stall_penalty"] == -0.05
    assert rows[150]["stall_penalty"] == rows[150]["progress_C"] == 0
    assert rows[-1]["no_progress_cut"] == 1
