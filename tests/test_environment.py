"""Finite-horizon and reproducibility checks for the shared environment."""

import numpy as np
import pytest

import tsp_rl.environment as environment_module
from tsp_rl.environment import (
    GAIN_WINDOW,
    POSITION_FEATURES,
    PositionTSPEnv,
    TSPEnv,
    make_env,
)
from tsp_rl.instances import tour_length
from tsp_rl.operators import (
    OPERATORS,
    TOLERANCE,
    Move,
    apply_move,
    best_move,
    move_positions,
)


def test_reset_rejects_non_finite_coordinates():
    """A NaN city fails at reset, not later inside a neighborhood search."""
    coordinates = np.random.default_rng(0).random((5, 2))
    coordinates[2, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        TSPEnv(sizes=(5,)).reset(options={"coordinates": coordinates})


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


def test_step_applies_best_move_of_chosen_neighborhood():
    """One iteration is the chosen neighborhood's best move, or a no-op."""
    env = TSPEnv(sizes=(12,), budget=60)
    env.reset(seed=5)
    actions = np.random.default_rng(0).integers(len(OPERATORS), size=60)
    outcomes = set()
    for action in actions:
        before = env.tour.copy()
        move = best_move(OPERATORS[action], before, env.distances)
        _, reward, _, _, info = env.step(int(action))
        improves = move.gain > TOLERANCE
        outcomes.add(improves)
        expected_tour = apply_move(before, move) if improves else before
        np.testing.assert_array_equal(info["tour"], expected_tour)
        assert reward == pytest.approx(move.gain if improves else 0.0, abs=1e-12)
        assert info["applied"] == improves
        assert info["evaluated_moves"] == move.evaluated
        assert info["length"] == tour_length(info["tour"], env.distances)
    assert outcomes == {True, False}


def test_observation_tracks_last_and_recent_gains():
    """The state matches each operator's gain history, rebuilt independently."""
    env = TSPEnv(sizes=(15,), budget=40)
    env.reset(seed=2)
    actions = np.random.default_rng(1).integers(len(OPERATORS), size=40)
    rewards = np.zeros((len(actions), len(OPERATORS)))
    last = np.zeros(len(OPERATORS))
    for step, action in enumerate(actions):
        observation, reward, _, _, info = env.step(int(action))
        rewards[step, action] = reward
        last[action] = reward
        recent = rewards[max(0, step + 1 - GAIN_WINDOW) : step + 1].sum(axis=0)
        expected = [
            info["length"] / env.initial_length,
            *(last / env.initial_length),
            *(recent / env.initial_length),
            (env.budget - step - 1) / env.budget,
        ]
        np.testing.assert_allclose(observation, expected, rtol=1e-6, atol=1e-7)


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


def test_extended_state_flags_failures_on_the_current_tour():
    """Flags mark operators that failed on this tour and clear when it changes."""
    env = TSPEnv(sizes=(12,), budget=60, extended_state=True)
    observation, _ = env.reset(seed=5)
    base = 2 * len(OPERATORS) + 2
    assert observation.shape == env.observation_space.shape == (base + 4,)
    failed = np.zeros(len(OPERATORS), dtype=bool)
    for action in np.random.default_rng(0).integers(len(OPERATORS), size=60):
        observation, _, _, _, info = env.step(int(action))
        if info["applied"]:
            failed[:] = False
        else:
            failed[action] = True
        np.testing.assert_array_equal(observation[base : base + 3], failed)
        assert observation[-1] == pytest.approx(
            info["best_length"] / env.initial_length
        )
        assert info["best_length"] == info["length"]


def test_kicks_restart_from_the_best_tour_and_reward_new_bests_only():
    """2-opt kicks after each failure; rewards add up to the best tour's gain."""
    budget = 80
    env = TSPEnv(sizes=(20,), budget=budget, kick_operators=frozenset({"2opt"}))
    _, initial = env.reset(seed=3)
    rewards, kicks = [], 0
    for _ in range(budget):
        best_before = env.best_length
        _, reward, _, _, info = env.step(OPERATORS.index("2opt"))
        rewards.append(reward)
        kicks += info["kicked"]
        assert info["kicked"] == (not info["applied"])
        assert reward == best_before - info["best_length"] >= 0
        assert info["best_length"] <= info["length"]
        assert info["length"] == pytest.approx(
            tour_length(info["tour"], env.distances)
        )
        assert sorted(info["tour"]) == list(range(20))
    assert kicks > 0
    assert sum(rewards) == pytest.approx(initial["length"] - info["best_length"])


def test_kick_options_are_checked():
    """Kicks need known operators and instances large enough to cut."""
    for operators in (frozenset(), frozenset({"3opt"})):
        with pytest.raises(ValueError, match="kick_operators"):
            TSPEnv(kick_operators=operators)
    env = TSPEnv(sizes=(5,), kick_operators=frozenset(OPERATORS))
    with pytest.raises(ValueError, match="at least"):
        env.reset(seed=0)


def position_action(operator: str, first: int, second: int, max_size: int) -> int:
    """Number a move as the position-choice environment does."""
    return (OPERATORS.index(operator) * max_size + first) * max_size + second


def test_position_step_evaluates_and_applies_only_the_chosen_move():
    """One position-choice iteration costs one evaluation and acts like TSPEnv.

    Choosing each neighborhood's best move replays the tours of
    test_step_applies_best_move_of_chosen_neighborhood, where both outcomes occur.
    """
    max_size = 15
    env = PositionTSPEnv(sizes=(12,), budget=60, max_size=max_size)
    env.reset(seed=5)
    actions = np.random.default_rng(0).integers(len(OPERATORS), size=60)
    outcomes = set()
    for step, action in enumerate(actions):
        before = env.tour.copy()
        move = best_move(OPERATORS[action], before, env.distances)
        _, reward, terminated, truncated, info = env.step(
            position_action(move.operator, move.first, move.second, max_size)
        )
        improves = move.gain > TOLERANCE
        outcomes.add(improves)
        expected_tour = apply_move(before, move) if improves else before
        np.testing.assert_array_equal(info["tour"], expected_tour)
        assert reward == pytest.approx(move.gain if improves else 0.0, abs=1e-12)
        assert info["applied"] == improves
        assert info["evaluated_moves"] == 1
        assert info["operator"] == move.operator
        assert terminated == (step == 59)
        assert not truncated
    assert outcomes == {True, False}


def test_position_mask_allows_each_move_until_it_fails_on_the_tour():
    """Masks hide moves outside the instance, and failed moves until it changes."""
    size, max_size = 6, 8
    env = PositionTSPEnv(sizes=(size,), budget=200, max_size=max_size)
    env.reset(seed=1)
    moves = {
        position_action(operator, first, second, max_size)
        for operator in OPERATORS
        for first, second in zip(*move_positions(operator, size), strict=True)
    }
    assert len(moves) == env.action_masks().sum()
    for invalid in (("swap", 0, size), ("2opt", 0, 1), ("relocate", 3, 2)):
        with pytest.raises(ValueError, match="Invalid move"):
            env.step(position_action(*invalid, max_size))
    rng = np.random.default_rng(2)
    failed: set[int] = set()
    for _ in range(200):
        allowed = set(np.flatnonzero(env.action_masks()).tolist())
        # Once every move has failed, any move is an equally certain no-op.
        assert allowed == ((moves - failed) or moves)
        action = int(rng.choice(sorted(allowed)))
        _, _, _, _, info = env.step(action)
        failed = set() if info["applied"] else failed | {action}
    env.tried[:] = env.valid
    assert set(np.flatnonzero(env.action_masks()).tolist()) == moves


def test_position_state_lists_cities_in_tour_order():
    """After the specified state, each tour position gives its city and edge."""
    size, max_size = 7, 10
    env = PositionTSPEnv(sizes=(size,), budget=5, max_size=max_size)
    observation, _ = env.reset(seed=3)
    base = 2 * len(OPERATORS) + 2
    assert observation.shape == env.observation_space.shape
    assert observation.shape == (base + POSITION_FEATURES * max_size,)
    specified, _ = TSPEnv(sizes=(size,), budget=5).reset(seed=3)
    np.testing.assert_array_equal(observation[:base], specified)
    positions = observation[base:].reshape(max_size, POSITION_FEATURES)
    tour = env.tour
    edges = env.distances[tour, np.roll(tour, -1)]
    np.testing.assert_allclose(positions[:size, :2], env.coordinates[tour], rtol=1e-6)
    np.testing.assert_allclose(positions[:size, 2], edges, rtol=1e-6)
    np.testing.assert_array_equal(positions[:size, 3], 1)
    np.testing.assert_array_equal(positions[size:], 0)


def test_position_options_are_checked():
    """States are padded to max_size, and position choice has no kicks."""
    with pytest.raises(ValueError, match="max_size"):
        PositionTSPEnv(sizes=(20,), max_size=10)
    env = PositionTSPEnv(sizes=(5,), max_size=6)
    with pytest.raises(ValueError, match="at most"):
        env.reset(options={"coordinates": np.random.default_rng(0).random((7, 2))})
    with pytest.raises(ValueError, match="neither"):
        make_env((8,), 10, kick_operators=frozenset(OPERATORS), positions=8)
    with pytest.raises(ValueError, match="neither"):
        make_env((8,), 10, extended_state=True, positions=8)
    assert type(make_env((8,), 10)) is TSPEnv
    assert type(make_env((8,), 10, positions=8)) is PositionTSPEnv
