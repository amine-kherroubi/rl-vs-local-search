"""Fair starting conditions and reference determinism."""

import sys

import numpy as np
import pytest

from scripts.evaluate import (
    evaluate_episode,
    first_local_optimum_iteration,
    instance_coordinates,
    main,
)
from tsp_rl.instances import distance_matrix, nearest_neighbor_tour, tour_length
from tsp_rl.reference import solve_reference


def test_baselines_share_start_and_budget():
    """All baseline rows start from one tour and use the full budget."""
    coordinates = instance_coordinates(6, 0, 1234)
    distances = distance_matrix(coordinates)
    initial_length = tour_length(nearest_neighbor_tour(distances), distances)
    for method in ("2opt", "random", "vnd"):
        rows = evaluate_episode(
            coordinates, method, initial_length, 12, np.random.default_rng(4)
        )
        assert len(rows) == 12
        assert rows[0]["iteration"] == 1
        assert rows[-1]["iteration"] == 12
        assert all(row["length"] <= initial_length + 1e-12 for row in rows)
        assert rows[-1]["cumulative_evaluated_moves"] == sum(
            row["evaluated_moves"] for row in rows
        )


def test_reference_is_repeatable():
    """A fixed solution limit yields the same tour on repeated solves."""
    coordinates = instance_coordinates(6, 1, 1234)
    first = solve_reference(coordinates, solution_limit=10)
    second = solve_reference(coordinates, solution_limit=10)
    assert first[0] == pytest.approx(second[0])
    assert first[1] == second[1]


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


def test_local_optimum_requires_all_relevant_failed_neighborhoods():
    """An improvement clears failures observed on the previous tour."""
    rows = [
        {"iteration": 1, "operator": "2opt", "applied": False},
        {"iteration": 2, "operator": "swap", "applied": False},
        {"iteration": 3, "operator": "relocate", "applied": True},
        {"iteration": 4, "operator": "relocate", "applied": False},
        {"iteration": 5, "operator": "2opt", "applied": False},
        {"iteration": 6, "operator": "swap", "applied": False},
    ]
    assert first_local_optimum_iteration(rows, "random") == 6
    assert first_local_optimum_iteration(rows[:5], "random") is None
    assert first_local_optimum_iteration(rows, "2opt") == 1


def test_eval_seeds_writes_multiple_random_rollouts(tmp_path, monkeypatch):
    """Multi-seed random evaluation writes one complete episode per rollout seed."""
    import pandas as pd

    config = tmp_path / "experiment.toml"
    config.write_text(
        "[experiment]\n"
        "budget = 5\n"
        "test_sizes = [6]\n"
        "test_seed = 82001\n"
        "test_instances_per_size = 1\n"
        "reference_solution_limit = 10\n"
    )
    output = tmp_path / "random_seeds.csv"
    cache = tmp_path / "references.csv"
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
            "random",
            "--eval-seeds",
            "101",
            "202",
            "--output",
            str(output),
            "--reference-cache",
            str(cache),
        ],
    )
    main()
    frame = pd.read_csv(output)
    assert len(frame) == 10
    assert sorted(frame["training_seed"].unique().tolist()) == [101, 202]
    assert frame["starting_length"].nunique() == 1
    assert frame["instance_key"].nunique() == 1


def test_evaluate_episode_supports_ppo():
    """PPO model predictions run cleanly inside the shared evaluation loop."""
    from stable_baselines3 import PPO

    from tsp_rl.environment import TSPEnv

    coordinates = instance_coordinates(6, 2, 1234)
    model = PPO("MlpPolicy", TSPEnv(sizes=(6,), budget=4), n_steps=4, batch_size=2)
    rows = evaluate_episode(coordinates, "ppo", 1.0, 4, np.random.default_rng(0), model)
    assert len(rows) == 4
    assert all(row["operator"] in ("2opt", "relocate", "swap") for row in rows)


def test_evaluate_episode_supports_position_methods():
    """Position-selection random and MaskablePPO evaluate 1 candidate per step."""
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker

    from tsp_rl.position_env import PositionTSPEnv
    from tsp_rl.position_policy import PairwisePositionPolicy

    coordinates = instance_coordinates(6, 3, 1234)
    rand_rows = evaluate_episode(
        coordinates,
        "position_random",
        1.0,
        5,
        np.random.default_rng(0),
        max_size=8,
    )
    assert len(rand_rows) == 5
    assert all(row["evaluated_moves"] == 1 for row in rand_rows)
    assert rand_rows[-1]["cumulative_evaluated_moves"] == 5

    env = ActionMasker(
        PositionTSPEnv(sizes=(6,), max_size=8, budget=5),
        lambda e: e.unwrapped.action_masks(),
    )
    model = MaskablePPO(
        PairwisePositionPolicy, env, n_steps=4, batch_size=2, device="cpu"
    )
    ppo_rows = evaluate_episode(
        coordinates,
        "position_ppo",
        1.0,
        5,
        np.random.default_rng(0),
        model=model,
        max_size=8,
    )
    assert len(ppo_rows) == 5
    assert all(row["evaluated_moves"] == 1 for row in ppo_rows)
    assert ppo_rows[-1]["cumulative_evaluated_moves"] == 5
