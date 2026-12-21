"""Kiểm tra wrapper định hình phần thưởng CastleRewardShaping của Chi."""
import gymnasium as gym
import numpy as np
import pytest

from mario_ppo.wrappers import CastleRewardShaping


class _FakeCastleEnv(gym.Env):
    """Môi trường giả lập tọa độ x_pos và cờ flag_get theo kịch bản cho trước."""

    observation_space = gym.spaces.Box(0, 255, (240, 256, 3), np.uint8)
    action_space = gym.spaces.Discrete(7)

    def __init__(self, trajectory):
        self._trajectory = trajectory
        self._idx = 0

    def reset(self, seed=None, options=None):
        self._idx = 0
        x0 = self._trajectory[0][0] if self._trajectory else 40
        return np.zeros((240, 256, 3), np.uint8), {"x_pos": x0}

    def step(self, action):
        x, flag, term = self._trajectory[self._idx]
        self._idx = min(self._idx + 1, len(self._trajectory) - 1)
        reward = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.zeros((240, 256, 3), np.uint8), reward, term, False, {"x_pos": x, "flag_get": flag}


def test_progress_bonus_only_rewards_new_best_x():
    traj = [
        (40, False, False),   # bằng x0 -> không thưởng tiến độ
        (50, False, False),   # +10 px mới
        (45, False, False),   # đi lùi -> không thưởng
        (50, False, False),   # đi lại chỗ cũ -> không thưởng
        (60, False, False),   # +10 px mới
    ]
    env = CastleRewardShaping(_FakeCastleEnv(traj), progress_bonus=0.05)
    env.reset()
    rewards = [float(env.step(0)[1][0]) for _ in traj]
    assert rewards[0] == pytest.approx(1.0)
    assert rewards[1] == pytest.approx(1.5)
    assert rewards[2] == pytest.approx(1.0)
    assert rewards[3] == pytest.approx(1.0)
    assert rewards[4] == pytest.approx(1.5)


def test_flag_bonus_added_only_on_flag_get():
    traj = [
        (100, False, False),
        (2260, True, True),
    ]
    env = CastleRewardShaping(_FakeCastleEnv(traj), flag_bonus=10.0)
    env.reset()
    _, r0, term0, _, _ = env.step(0)
    _, r1, term1, _, _ = env.step(0)
    assert float(r0[0]) == pytest.approx(1.0)
    assert not term0
    assert float(r1[0]) == pytest.approx(11.0)
    assert term1


def test_stall_penalty_and_truncation():
    traj = [(40, False, False)] * 6
    env = CastleRewardShaping(
        _FakeCastleEnv(traj),
        stall_grace_steps=2,
        stall_penalty=0.25,
        max_no_progress_steps=5,
    )
    env.reset()
    outs = [env.step(0) for _ in range(5)]
    # bước 1, 2 trong grace period -> không phạt
    assert float(outs[0][1][0]) == pytest.approx(1.0)
    assert float(outs[1][1][0]) == pytest.approx(1.0)
    # bước 3, 4, 5 vượt grace period -> phạt 0.25 mỗi bước
    assert float(outs[2][1][0]) == pytest.approx(0.75)
    assert float(outs[3][1][0]) == pytest.approx(0.75)
    assert float(outs[4][1][0]) == pytest.approx(0.75)
    # bước 5 chạm ngưỡng max_no_progress_steps -> bị cắt (truncated=True, terminated=False)
    assert not outs[3][3]
    assert not outs[4][2] and outs[4][3]
    assert outs[4][4]["stalled"]
    assert "stalled" not in outs[3][4]


def test_cap_counts_only_new_pixels_and_keeps_stall_clock_and_flag():
    traj = [(x, False, False) for x in (3159, 3165, 3159, 3165, 3167)] + [(3168, True, True)]
    env = CastleRewardShaping(_FakeCastleEnv(traj), progress_bonus=.01, progress_cap=3161,
                              flag_bonus=10, max_no_progress_steps=3)
    for _ in range(2):
        env.reset()
        outs = [env.step(0) for _ in traj]
        assert [o[1][0] for o in outs] == pytest.approx([1, 1.02, 1, 1, 1, 11])
        assert not any(o[3] for o in outs)
        assert outs[-1][4]["episode_shaping"] == pytest.approx([.02, 10, 0, .07])


def test_jump_filter_and_exact_stall_boundary():
    env = CastleRewardShaping(_FakeCastleEnv([(40, False, False), (140, False, False)]),
                              progress_bonus=.01, progress_cap=100, max_no_progress_steps=150,
                              stall_penalty=.05)
    env.reset()
    env.step(0)
    assert env.step(0)[4]["shaping"] == pytest.approx([0] * 4)
    for _ in range(149):
        assert not env.step(0)[3]
    _, _, term, trunc, info = env.step(0)
    assert trunc and not term and info["stalled"]
    assert info["episode_shaping"] == pytest.approx([0, 0, -6, 0])


def test_train_cap_gamma_and_clean_evaluation():
    from mario_ppo.env import make_env
    for evaluate in (False, True):
        env = make_env("4-2", shaping_progress_cap=3161, shaping_progress_bonus=.01,
                       gamma=.99, eval_mode=evaluate)
        try:
            env.reset(seed=11)
            if evaluate:
                assert not env.has_wrapper_attr("progress_cap")
                assert not isinstance(env, gym.wrappers.NormalizeReward)
                assert "shaping" not in env.step(0)[4]
            else:
                assert env.get_wrapper_attr("progress_cap") == 3161
                assert env.gamma == .99
                assert "shaping" in env.step(0)[4]
        finally:
            env.close()
