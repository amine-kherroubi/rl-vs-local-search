"""Fair starting conditions and reference determinism."""

import sys

import numpy as np
import pytest

from scripts.evaluate import evaluate_episode, instance_coordinates, main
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
