"""Unit tests for the position-selection TSP environment and masking."""

import numpy as np
import pytest

from tsp_rl.baselines import PositionRandomPolicy
from tsp_rl.position_env import PositionTSPEnv


@pytest.mark.parametrize("size,expected_valid", [(20, 720), (35, 2310), (50, 4800)])
def test_action_mask_counts_match_full_neighborhood_sizes(
    size: int, expected_valid: int
):
    """Valid mask counts equal 2opt + relocate + swap candidate totals."""
    env = PositionTSPEnv(sizes=(size,), max_size=50, budget=5)
    env.reset(seed=1)
    assert int(env.action_masks().sum()) == expected_valid


def test_every_masked_action_preserves_valid_tour_and_exact_length():
    """Every valid action at size=6 executes cleanly and matches tour length."""
    env = PositionTSPEnv(sizes=(6,), max_size=8, budget=200, accept_non_improving=True)
    obs, initial = env.reset(seed=3)
    assert obs.shape == (5 * 8 + 3,)
    mask = env.action_masks()
    for action in np.flatnonzero(mask):
        env.reset(seed=3)
        _, reward, _, _, info = env.step(int(action))
        assert sorted(info["tour"]) == list(range(6))
        assert info["evaluated_moves"] == 1
        assert reward == pytest.approx(initial["length"] - info["length"])
    for invalid_action in np.flatnonzero(~mask)[:5]:
        env.reset(seed=3)
        with pytest.raises(ValueError, match="structurally invalid"):
            env.step(int(invalid_action))


@pytest.mark.parametrize("accept_non_improving", [False, True])
def test_position_episode_budget_and_telescoping_rewards(accept_non_improving: bool):
    """Episodes run 200 steps, terminate cleanly, and rewards telescope to gain."""
    env = PositionTSPEnv(
        sizes=(10,),
        max_size=12,
        budget=200,
        accept_non_improving=accept_non_improving,
    )
    _, initial = env.reset(seed=11)
    policy = PositionRandomPolicy(np.random.default_rng(11))
    rewards = []
    for step in range(200):
        action = policy.choose(env.action_masks())
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        assert reward >= 0.0
        assert terminated == (step == 199)
        assert not truncated
        assert obs[-1] == pytest.approx((199 - step) / 200)
    assert sum(rewards) == pytest.approx(initial["length"] - info["length"])
    with pytest.raises(RuntimeError):
        env.step(0)


def test_failed_move_is_masked_until_tour_changes():
    """Failed candidate moves stay masked on the same tour and clear after a change."""
    env = PositionTSPEnv(sizes=(6,), max_size=6, budget=80, accept_non_improving=False)
    env.reset(seed=0)
    base_count = int(env.action_masks().sum())
    bad_action = next(
        int(idx)
        for idx in np.flatnonzero(env.action_masks())
        if env.step(int(idx))[4]["applied"] is False
    )
    assert int(env.action_masks().sum()) == base_count - 1
    assert not env.action_masks()[bad_action]
    improved = False
    for idx in np.flatnonzero(env.action_masks()):
        _, _, _, _, info = env.step(int(idx))
        if info["applied"]:
            improved = True
            break
    assert improved
    assert int(env.action_masks().sum()) == base_count
