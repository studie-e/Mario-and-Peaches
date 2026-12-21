import random
import numpy as np
import pytest
import gymnasium as gym
from scripts.entropy_lab import UCB, ARMS, reproduce
from scripts.reward_fork_42 import Window, check_update
from scripts.branch_42 import metrics
from mario_ppo.wrappers import CastleRewardShaping


def test_historical_replay_requires_weights_even_when_rounded_metrics_match():
    stats = dict(policy_loss=-0.01143, value_loss=1.5814, entropy=1.10582,
                 approx_kl=0.021019579813582823, clipfrac=0.16626)
    row = {k: str(round(v,5)) for k,v in stats.items()}
    ref = dict(actions="a", model="before")
    assert not check_update(ref, stats, row, ref)
    assert set(check_update(dict(ref, model="after"), stats, row, ref)) == {"model"}
    drift = dict(stats, approx_kl=0.021005061731557362)
    assert set(check_update(dict(ref, model="after"), drift, row, ref)) == {"model","approx_kl"}
    assert set(check_update(ref, dict(stats, policy_loss=-0.01140), row)) == {"policy_loss"}


def test_ucb_uses_each_arm_and_prefers_higher_gain():
    b = UCB()
    for i, val in enumerate([0., .6, -.2]):
        assert b.choose() == i
        b.record(i, val)
    assert b.choose() == 1
    assert b.counts == [1,1,1]
    with pytest.raises(ValueError):
        b.record(0,2)


def test_pbt_has_no_leak_between_equal_members():
    pop = [(f"ck{i}", beta,i) for i,beta in enumerate([.003,.01,.02,.03])]
    assert reproduce(pop,[0]*4,random.Random(2)) == pop
    new = reproduce(pop,[.2,.3,.9,.1],random.Random(2))
    assert new[3][0] == "ck2" and new[3][2] == 2
    assert ARMS[0] <= new[3][1] <= ARMS[-1] and new[3][1] != .02
    assert new[:3] == pop[:3]


def test_metrics_requires_matched_actions():
    state = dict(state_id="s",obs_hash="h",entropy=0., **{f"p{i}":float(i==0) for i in range(7)})
    rows = [dict(obs_hash="h",valid=1,continuation_seed=2,action=i,flag=int(i==2)) for i in range(7)]
    assert metrics(state,rows[:6]) is None
    assert metrics(state,rows)["R"] == 1.
    assert metrics(state,rows)["D"] == 1.
    with pytest.raises(ValueError):
        metrics(state,rows+rows[:1])
    with pytest.raises(ValueError):
        metrics(state,[dict(rows[0],obs_hash="other")])


class Dummy(gym.Env):
    def reset(self, **kwargs):
        self.x=3159
        return 0, dict(x_pos=self.x)

    def step(self, action):
        self.x+=6
        return 0,np.zeros(5,np.float32),False,False,dict(x_pos=self.x)


@pytest.mark.parametrize("fraction",[0.,.5,1.])
@pytest.mark.parametrize("target", [39, 61])
def test_window_crosses_cap_and_expires_even_on_reset(fraction, target):
    env=Window(CastleRewardShaping(Dummy(),progress_bonus=.01), fraction, 2, target)
    env.tick=(target-1)*2-1
    for expected in [0.,fraction,fraction,0.]:
        env.reset()
        _,reward,_,_,info=env.step(0)
        assert info["shaping"][3] == pytest.approx(.04*expected)
        assert info["shaping"][0] == pytest.approx(.06-.04*expected)
        assert reward[0] == pytest.approx(.06-.04*expected)
