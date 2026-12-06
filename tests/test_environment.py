"""Finite-horizon and reproducibility checks for the shared environment."""

import numpy as np
import pytest

import tsp_rl.environment as environment_module
from tsp_rl.environment import TSPEnv
from tsp_rl.operators import TOLERANCE, Move


def test_episode_budget_reward_and_termination():
    """An episode uses every step and rewards telescope to total gain."""
    env = TSPEnv(sizes=(8,), budget=200)
    _, initial = env.reset(seed=7)
    rewards = []
    for step in range(200):
        observation, reward, terminated, truncated, info = env.step(step % 3)
        rewards.append(reward)
        assert terminated == (step == 199)
        assert not truncated
        assert observation[-1] == pytest.approx((199 - step) / 200)
    assert sum(rewards) == pytest.approx(initial["length"] - info["length"])
    with pytest.raises(RuntimeError):
        env.step(0)


def test_no_op_and_seed_reproducibility():
    """Repeated seeded episodes match and failed moves keep the tour."""
    episodes = []
    for _ in range(2):
        env = TSPEnv(sizes=(8,), budget=200)
        initial_observation, initial = env.reset(seed=11)
        records = [(initial_observation.copy(), initial["tour"].copy())]
        previous_tour = initial["tour"]
        for _ in range(200):
            observation, reward, _, _, info = env.step(0)
            if not info["applied"]:
                assert reward == 0
                np.testing.assert_array_equal(info["tour"], previous_tour)
            records.append((observation.copy(), info["tour"].copy()))
            previous_tour = info["tour"]
        assert not records[-1][0][1]  # A failed 2-opt has zero last gain.
        episodes.append(records)
    for left, right in zip(*episodes, strict=True):
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])


def test_applied_records_the_move_not_rounded_reward(monkeypatch):
    """A changed tour is marked applied even near the numerical threshold."""
    env = TSPEnv(sizes=(4,), budget=1)
    env.reset(seed=3)
    initial_length = env.length
    original_tour = env.tour.copy()
    monkeypatch.setattr(
        environment_module,
        "best_move",
        lambda *args: Move("2opt", 0, 2, TOLERANCE * 1.1, 2),
    )
    monkeypatch.setattr(
        environment_module,
        "tour_length",
        lambda *args: initial_length - TOLERANCE / 2,
    )
    _, reward, _, _, info = env.step(0)
    assert info["applied"]
    assert 0 < reward < TOLERANCE
    assert not np.array_equal(info["tour"], original_tour)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_reset_rejects_non_finite_coordinates(bad_value: float):
    """Externally supplied coordinates with NaN or Inf must fail loudly."""
    env = TSPEnv(sizes=(4,), budget=1)
    coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [bad_value, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        env.reset(options={"coordinates": coordinates})
