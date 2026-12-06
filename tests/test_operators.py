"""Compare vectorized neighborhood searches with explicit enumeration."""

import numpy as np
import pytest

from tsp_rl.instances import distance_matrix, generate_instance, tour_length
from tsp_rl.operators import (
    TIE_TOLERANCE,
    Move,
    _best_index,
    apply_move,
    best_move,
    move_gain,
)


def all_moves(operator: str, size: int):
    """Enumerate all distinct moves in index order."""
    if operator == "2opt":
        return [
            (first, second)
            for first in range(size)
            for second in range(first + 2, size)
            if (first, second) != (0, size - 1)
        ]
    if operator == "relocate":
        return [
            (first, second)
            for first in range(size)
            for second in range(size)
            if second not in (first, (first - 1) % size)
        ]
    return [
        (first, second) for first in range(size) for second in range(first + 1, size)
    ]


@pytest.mark.parametrize("operator", ["2opt", "relocate", "swap"])
@pytest.mark.parametrize("size", [4, 5, 8])
def test_best_move_matches_brute_force(operator: str, size: int):
    """Check every candidate, including adjacent swaps and relocations."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        distances = distance_matrix(generate_instance(size, rng))
        tour = rng.permutation(size)
        old_length = tour_length(tour, distances)
        candidates = all_moves(operator, size)
        exact = []
        for first, second in candidates:
            moved = apply_move(tour, Move(operator, first, second, 0.0, 0))
            assert sorted(moved) == list(range(size))
            exact.append(old_length - tour_length(moved, distances))
        best = best_move(operator, tour, distances)
        best_index = next(
            index
            for index, gain in enumerate(exact)
            if gain >= max(exact) - TIE_TOLERANCE
        )
        assert best.evaluated == len(candidates)
        assert (best.first, best.second) == candidates[best_index]
        assert best.gain == pytest.approx(exact[best_index], abs=1e-12)
        for (first, second), expected_gain in zip(candidates, exact, strict=True):
            assert move_gain(operator, tour, distances, first, second) == pytest.approx(
                expected_gain, abs=1e-12
            )


def test_move_gain_rejects_invalid_pairs():
    """Single-move gain rejects structurally invalid positions."""
    distances = distance_matrix(generate_instance(5, np.random.default_rng(0)))
    tour = np.arange(5)
    with pytest.raises(ValueError, match="Invalid 2opt pair"):
        move_gain("2opt", tour, distances, 0, 4)
    with pytest.raises(ValueError, match="Invalid relocate pair"):
        move_gain("relocate", tour, distances, 2, 1)
    with pytest.raises(ValueError, match="Invalid swap pair"):
        move_gain("swap", tour, distances, 3, 2)


def test_tie_tolerance_does_not_hide_improvement():
    """A near tie below the move threshold cannot win over a valid move."""
    gains = np.asarray([0.8e-9, 1.2e-9])
    assert _best_index(gains) == 1
    assert _best_index(np.asarray([1.2e-9, 1.2e-9 + 1e-14])) == 0
