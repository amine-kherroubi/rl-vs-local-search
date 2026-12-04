"""Fair starting conditions, baseline schedules and reference determinism."""

import csv
import sys
from itertools import pairwise

import numpy as np
import pytest

import tsp_rl.reference as reference_module
from scripts.evaluate import main
from tsp_rl.baselines import RandomMovePolicy, VNDPolicy
from tsp_rl.environment import PositionTSPEnv
from tsp_rl.evaluation import (
    BASELINES,
    POSITION_BASELINES,
    env_options,
    evaluate_episode,
    first_local_optimum_iteration,
    make_policy,
    method_env_options,
    wasted_actions,
)
from tsp_rl.instances import (
    distance_matrix,
    instance_coordinates,
    nearest_neighbor_tour,
    tour_length,
)
from tsp_rl.operators import OPERATORS
from tsp_rl.reference import ReferenceCache, solve_reference


def fake_reference(
    coordinates: np.ndarray, solution_limit: int
) -> tuple[float, list[int]]:
    """Stand in for OR-Tools with a value that reveals the solution limit."""
    return float(solution_limit), list(range(len(coordinates)))


def test_baselines_share_start_and_budget():
    """Each baseline starts from the nearest-neighbor tour and never lengthens it."""
    coordinates = instance_coordinates(6, 0, 1234)
    distances = distance_matrix(coordinates)
    initial_length = tour_length(nearest_neighbor_tour(distances), distances)
    for method in (*BASELINES, *POSITION_BASELINES):
        policy = make_policy(method, np.random.default_rng(4))
        options = method_env_options(method, {}, kicks=False, max_size=8)
        rows = evaluate_episode(coordinates, policy, initial_length, 12, **options)
        assert [row["iteration"] for row in rows] == list(range(1, 13))
        assert all(row["starting_length"] == initial_length for row in rows)
        lengths = [initial_length, *(row["length"] for row in rows)]
        assert all(later <= earlier for earlier, later in pairwise(lengths))
        assert rows[-1]["cumulative_evaluated_moves"] == sum(
            row["evaluated_moves"] for row in rows
        )


def test_make_policy_fails_loudly():
    """Anything but a baseline, agent or not, needs a trained model."""
    for method in ("dqn", "ppo", "unknown"):
        with pytest.raises(ValueError, match="needs a trained model"):
            make_policy(method, np.random.default_rng(0))


def test_unknown_method_is_rejected(tmp_path, monkeypatch):
    """Agents come from the config, so a name missing there is an error."""
    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\ntest_instances_per_size = 1\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--config", str(config), "--split", "test", "--methods", "dqn"],
    )
    with pytest.raises(SystemExit, match="2"):
        main()


def test_agent_is_evaluated_in_its_training_setting(tmp_path, monkeypatch):
    """An agent trained with kicks cannot be evaluated without them."""
    config = tmp_path / "experiment.toml"
    config.write_text(
        "[experiment]\ntest_instances_per_size = 1\n"
        '[agents.dqn_kicks]\nalgorithm = "dqn"\nextended_state = true\nkicks = true\n'
        "positions = false\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--config",
            str(config),
            "--split",
            "test",
            "--methods",
            "dqn_kicks",
            "--model",
            str(tmp_path / "model.zip"),
            "--training-seed",
            "1",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        main()


def test_vnd_policy_schedule():
    """VND advances after a failure, stays on swap, and restarts on success."""
    policy = VNDPolicy()
    observation = np.zeros(0)  # VND ignores the state.
    mask = np.ones(len(OPERATORS), dtype=bool)
    choices = []
    for improved in (False, False, False, True, False, True):
        choices.append(OPERATORS[policy.choose(observation, mask)])
        policy.update(improved)
    assert choices == ["2opt", "relocate", "swap", "swap", "2opt", "relocate"]
    assert OPERATORS[policy.choose(observation, mask)] == "2opt"


def test_random_move_policy_draws_allowed_moves_of_every_operator():
    """The single-move control acts only through the environment's mask."""
    max_size = 10
    env = PositionTSPEnv(sizes=(8,), budget=100, max_size=max_size)
    observation, _ = env.reset(seed=0)
    policy = RandomMovePolicy(np.random.default_rng(0))
    operators = set()
    for _ in range(100):
        mask = env.action_masks()
        action = policy.choose(observation, mask)
        assert mask[action]
        operators.add(OPERATORS[action // max_size**2])
        observation, _, _, _, _ = env.step(action)
    assert operators == set(OPERATORS)


def test_single_move_episode_counts_one_evaluation_per_iteration():
    """Position-choice episodes spend the same budget, one move per iteration."""
    coordinates = instance_coordinates(20, 0, 1234)
    options = method_env_options("random_move", {}, kicks=False, max_size=50)
    assert options["positions"] == 50
    policy = make_policy("random_move", np.random.default_rng(3))
    rows = evaluate_episode(coordinates, policy, 1.0, 60, **options)
    assert [row["evaluated_moves"] for row in rows] == [1] * 60
    assert rows[-1]["cumulative_evaluated_moves"] == 60
    with pytest.raises(ValueError, match="neither"):
        evaluate_episode(
            coordinates,
            policy,
            1.0,
            5,
            seed=0,
            **method_env_options("random_move", {}, kicks=True, max_size=50),
        )


def test_single_move_baseline_is_rejected_with_kicks(tmp_path, monkeypatch):
    """Single-move methods have no kick setting."""
    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\ntest_instances_per_size = 1\n")
    argv = ["evaluate", "--config", str(config), "--split", "test", "--kicks"]
    monkeypatch.setattr(sys, "argv", [*argv, "--methods", "random_move"])
    with pytest.raises(SystemExit, match="2"):
        main()


def test_default_methods_follow_the_kick_setting(tmp_path, monkeypatch):
    """By default every baseline runs, single-move ones only without kicks."""
    config = tmp_path / "experiment.toml"
    config.write_text(
        "[experiment]\n"
        "budget = 2\n"
        "test_sizes = [6]\n"
        "train_max_size = 8\n"
        "validation_seed = 1\n"
        "test_seed = 2\n"
        "validation_instances_per_size = 1\n"
        "test_instances_per_size = 1\n"
        "reference_solution_limit = 1\n"
    )
    monkeypatch.setattr(reference_module, "solve_reference", fake_reference)
    expected = {False: {*BASELINES, *POSITION_BASELINES}, True: set(BASELINES)}
    for kicks, methods in expected.items():
        output = tmp_path / f"kicks_{kicks}.csv"
        argv = [
            "evaluate",
            "--config",
            str(config),
            "--split",
            "test",
            "--output",
            str(output),
            "--reference-cache",
            str(tmp_path / "references.csv"),
        ]
        monkeypatch.setattr(sys, "argv", [*argv, *(["--kicks"] if kicks else [])])
        main()
        with output.open(newline="") as handle:
            assert {row["method"] for row in csv.DictReader(handle)} == methods


def test_vnd_episode_follows_its_schedule():
    """The episode loop feeds each outcome back before the next choice."""
    rows = evaluate_episode(instance_coordinates(20, 0, 1234), VNDPolicy(), 1.0, 60)
    assert rows[0]["operator"] == "2opt"
    for previous, current in pairwise(rows):
        index = OPERATORS.index(previous["operator"])
        expected = 0 if previous["applied"] else min(index + 1, len(OPERATORS) - 1)
        assert current["operator"] == OPERATORS[expected]
    assert {row["operator"] for row in rows} == set(OPERATORS)


def test_kicked_episode_restarts_vnd_and_scores_the_best_tour():
    """After a kick VND starts over, and the gap follows the best tour found."""
    coordinates = instance_coordinates(20, 0, 1234)
    options = env_options("vnd", extended_state=False, kicks=True)
    rows = evaluate_episode(coordinates, VNDPolicy(), 1.0, 80, seed=5, **options)
    assert any(row["kicked"] for row in rows)
    for previous, current in pairwise(rows):
        index = OPERATORS.index(previous["operator"])
        changed = previous["applied"] or previous["kicked"]
        expected = 0 if changed else min(index + 1, len(OPERATORS) - 1)
        assert current["operator"] == OPERATORS[expected]
    best = [row["best_length"] for row in rows]
    assert all(later <= earlier for earlier, later in pairwise(best))
    assert all(row["best_length"] <= row["length"] for row in rows)
    assert rows[-1]["gap_percent"] == pytest.approx(100 * (best[-1] - 1.0))
    again = evaluate_episode(coordinates, VNDPolicy(), 1.0, 80, seed=5, **options)
    assert [(row["operator"], row["length"]) for row in again] == [
        (row["operator"], row["length"]) for row in rows
    ]


def test_kicked_episode_needs_a_seed():
    """Kicks are random, so an unseeded kicked episode could not be repeated."""
    with pytest.raises(ValueError, match="seed"):
        evaluate_episode(
            instance_coordinates(8, 0, 1),
            VNDPolicy(),
            1.0,
            5,
            kick_operators=frozenset(OPERATORS),
        )


def test_reference_is_repeatable_and_valid():
    """A fixed solution limit yields the same complete tour on repeated solves."""
    coordinates = instance_coordinates(9, 1, 1234)
    length, tour = solve_reference(coordinates, solution_limit=10)
    assert tour[0] == 0
    assert sorted(tour) == list(range(9))
    distances = distance_matrix(coordinates)
    assert length == pytest.approx(tour_length(np.asarray(tour), distances))
    assert solve_reference(coordinates, solution_limit=10) == (length, tour)


def test_reference_cache_is_keyed_by_coordinates_and_limit(tmp_path, monkeypatch):
    """Cached tours are reloaded from disk and never shared across limits."""
    calls = []

    def counting_reference(coordinates, solution_limit):
        calls.append(solution_limit)
        return fake_reference(coordinates, solution_limit)

    monkeypatch.setattr(reference_module, "solve_reference", counting_reference)
    path = tmp_path / "references.csv"
    first, second = instance_coordinates(5, 0, 1), instance_coordinates(5, 1, 1)
    cache = ReferenceCache(path, solution_limit=7)
    assert cache.get(first) == (7.0, [0, 1, 2, 3, 4])
    cache.get(first)
    assert calls == [7]
    reloaded = ReferenceCache(path, solution_limit=7)
    assert reloaded.get(first) == (7.0, [0, 1, 2, 3, 4])
    assert calls == [7]
    reloaded.get(second)
    assert calls == [7, 7]
    assert ReferenceCache(path, solution_limit=8).get(first)[0] == 8.0
    assert calls == [7, 7, 8]


def test_zero_instance_override_is_rejected(tmp_path, monkeypatch):
    """An explicit zero count cannot fall back to the full test count."""
    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\ntest_instances_per_size = 100\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--config", str(config), "--split", "test", "--instances", "0"],
    )
    with pytest.raises(SystemExit, match="2"):
        main()


def test_split_uses_its_own_instance_count(tmp_path, monkeypatch):
    """Without --instances, validation runs its configured count, not the test's."""
    config = tmp_path / "experiment.toml"
    config.write_text(
        "[experiment]\n"
        "budget = 2\n"
        "test_sizes = [5]\n"
        "train_max_size = 5\n"
        "validation_seed = 1\n"
        "test_seed = 2\n"
        "validation_instances_per_size = 2\n"
        "test_instances_per_size = 5\n"
        "reference_solution_limit = 1\n"
    )
    output = tmp_path / "validation.csv"
    monkeypatch.setattr(reference_module, "solve_reference", fake_reference)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--config",
            str(config),
            "--split",
            "validation",
            "--methods",
            "2opt",
            "--output",
            str(output),
            "--reference-cache",
            str(tmp_path / "references.csv"),
        ],
    )
    main()
    with output.open(newline="") as handle:
        instances = {row["instance"] for row in csv.DictReader(handle)}
    assert instances == {"0", "1"}


def step(iteration: int, operator: str, applied: bool, kicked: bool = False) -> dict:
    """Build one evaluation row as the local-optimum rules read it."""
    return {
        "iteration": iteration,
        "operator": operator,
        "applied": applied,
        "kicked": kicked,
    }


def test_local_optimum_requires_all_relevant_failed_neighborhoods():
    """An improvement clears failures observed on the previous tour."""
    rows = [
        step(1, "2opt", False),
        step(2, "swap", False),
        step(3, "relocate", True),
        step(4, "relocate", False),
        step(5, "2opt", False),
        step(6, "swap", False),
    ]
    assert first_local_optimum_iteration(rows, "random") == 6
    assert first_local_optimum_iteration(rows[:5], "random") is None
    assert first_local_optimum_iteration(rows, "2opt") == 1
    assert first_local_optimum_iteration(rows, "dqn") == 6


def test_wasted_actions_rerun_a_failed_operator_on_the_same_tour():
    """A rerun is avoidable only while another operator is untried on that tour."""
    rows = [
        step(1, "2opt", False),
        step(2, "2opt", False),
        step(3, "relocate", True),
        step(4, "2opt", False),
        step(5, "relocate", False),
        step(6, "swap", False),
        step(7, "swap", False),
    ]
    # Step 2 repeats a failure while relocate and swap are untried; step 4 runs
    # 2-opt on a new tour; step 7 comes after all three failed on one tour.
    assert wasted_actions(rows, "dqn") == (2, 1)
    assert wasted_actions(rows, "ppo") == (2, 1)
    assert wasted_actions(rows, "random") == (2, 1)


def test_a_kick_starts_a_new_tour_for_wasted_actions():
    """After a kick, a failed operator may succeed again, so it is not wasted."""
    rows = [
        step(1, "swap", False, kicked=True),
        step(2, "swap", False),
        step(3, "swap", False),
    ]
    assert wasted_actions(rows, "dqn") == (1, 1)
    assert first_local_optimum_iteration(rows, "dqn") is None


def test_wasted_action_that_improves_is_rejected():
    """Operators are deterministic, so a rerun on an unchanged tour cannot improve."""
    rows = [step(1, "swap", False), step(2, "swap", True)]
    with pytest.raises(ValueError, match="had failed"):
        wasted_actions(rows, "random")


def test_classical_schedules_waste_only_unavoidable_steps():
    """2-opt and VND rerun a failed operator only after their local optimum."""
    coordinates = instance_coordinates(20, 0, 1234)
    for method in ("2opt", "vnd"):
        policy = make_policy(method, np.random.default_rng(0))
        rows = evaluate_episode(coordinates, policy, 1.0, 60)
        optimum = first_local_optimum_iteration(rows, method)
        assert optimum is not None
        assert wasted_actions(rows, method) == (60 - optimum, 0)
        # With kicks, a method's local optimum triggers a kick at once.
        policy = make_policy(method, np.random.default_rng(0))
        options = env_options(method, extended_state=False, kicks=True)
        rows = evaluate_episode(coordinates, policy, 1.0, 60, seed=3, **options)
        assert any(row["kicked"] for row in rows)
        assert wasted_actions(rows, method) == (0, 0)
