"""Compare vectorized neighborhood searches with explicit enumeration."""

import numpy as np
import pytest

from tsp_rl.instances import distance_matrix, generate_instance, tour_length
from tsp_rl.operators import (
    OPERATORS,
    TIE_TOLERANCE,
    TOLERANCE,
    Move,
    _best_index,
    apply_move,
    best_move,
    evaluate_move,
    kick,
    move_positions,
    neighborhood,
)


def all_moves(operator: str, size: int) -> list[tuple[int, int]]:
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


def exact_gains(operator: str, tour: np.ndarray, distances: np.ndarray) -> list[float]:
    """Apply every move and measure how much it shortens the tour."""
    old_length = tour_length(tour, distances)
    gains = []
    for first, second in all_moves(operator, len(tour)):
        moved = apply_move(tour, Move(operator, first, second, 0.0, 0))
        np.testing.assert_array_equal(np.sort(moved), np.arange(len(tour)))
        gains.append(old_length - tour_length(moved, distances))
    return gains


def random_case(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a random tour and the distances of a random instance."""
    rng = np.random.default_rng(seed)
    distances = distance_matrix(generate_instance(size, rng))
    return rng.permutation(size), distances


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("size", [4, 5, 8, 13])
def test_every_gain_matches_brute_force(operator: str, size: int):
    """Each candidate's vectorized gain equals the recomputed length change."""
    for seed in range(5):
        tour, distances = random_case(size, seed)
        first, second, gains = neighborhood(operator, tour, distances)
        moves = list(zip(first.tolist(), second.tolist(), strict=True))
        assert moves == all_moves(operator, size)
        expected = exact_gains(operator, tour, distances)
        np.testing.assert_allclose(gains, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("size", [4, 5, 8, 13])
def test_single_move_matches_brute_force(operator: str, size: int):
    """Evaluating one listed move costs one evaluation and gives its exact gain."""
    first, second = move_positions(operator, size)
    moves = list(zip(first.tolist(), second.tolist(), strict=True))
    assert moves == all_moves(operator, size)
    for seed in range(3):
        tour, distances = random_case(size, seed)
        expected = exact_gains(operator, tour, distances)
        for (move_first, move_second), gain in zip(moves, expected, strict=True):
            move = evaluate_move(operator, tour, distances, move_first, move_second)
            assert (move.operator, move.first, move.second, move.evaluated) == (
                operator,
                move_first,
                move_second,
                1,
            )
            assert move.gain == pytest.approx(gain, abs=1e-12)


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("size", [4, 5, 8])
def test_best_move_matches_brute_force(operator: str, size: int):
    """The chosen move is the first candidate with the largest exact gain."""
    for seed in range(3):
        tour, distances = random_case(size, seed)
        candidates = all_moves(operator, size)
        exact = exact_gains(operator, tour, distances)
        best = best_move(operator, tour, distances)
        best_index = next(
            index
            for index, gain in enumerate(exact)
            if gain >= max(exact) - TIE_TOLERANCE
        )
        assert best.evaluated == len(candidates)
        assert (best.first, best.second) == candidates[best_index]
        assert best.gain == pytest.approx(exact[best_index], abs=1e-12)


@pytest.mark.parametrize(
    ("operator", "first", "second", "expected"),
    [
        ("2opt", 1, 4, [5, 3, 1, 4, 0, 2]),
        ("2opt", 0, 4, [5, 1, 4, 0, 3, 2]),
        ("relocate", 1, 4, [5, 0, 4, 1, 3, 2]),
        ("relocate", 4, 1, [5, 3, 1, 0, 4, 2]),
        ("relocate", 0, 3, [3, 0, 4, 5, 1, 2]),
        ("relocate", 5, 0, [5, 2, 3, 0, 4, 1]),
        ("swap", 1, 4, [5, 1, 0, 4, 3, 2]),
        ("swap", 0, 5, [2, 3, 0, 4, 1, 5]),
    ],
)
def test_apply_move_acts_on_positions(
    operator: str, first: int, second: int, expected: list[int]
):
    """Pin move semantics by hand, since the brute-force tests rely on them."""
    tour = np.array([5, 3, 0, 4, 1, 2])
    moved = apply_move(tour, Move(operator, first, second, 0.0, 0))
    np.testing.assert_array_equal(moved, expected)
    np.testing.assert_array_equal(tour, [5, 3, 0, 4, 1, 2])


def test_tie_below_threshold_does_not_hide_improvement():
    """A tied gain that would be a no-op loses to a tied gain that improves."""
    below = TOLERANCE - TIE_TOLERANCE / 4
    above = TOLERANCE + TIE_TOLERANCE / 4
    assert _best_index(np.asarray([below, above])) == 1
    assert _best_index(np.asarray([above, above + TIE_TOLERANCE / 4])) == 0


def edges(tour: np.ndarray) -> set[frozenset[int]]:
    """Return the undirected edges of a closed tour."""
    return {
        frozenset((int(start), int(end)))
        for start, end in zip(tour, np.roll(tour, -1), strict=True)
    }


def test_kick_replaces_three_edges_that_no_single_move_restores():
    """A kick yields a tour that no 2-opt, relocate or swap move can undo."""
    size = 9
    rng = np.random.default_rng(0)
    for _ in range(20):
        tour = rng.permutation(size)
        kicked = kick(tour, rng)
        assert sorted(kicked) == list(range(size))
        assert len(edges(tour) - edges(kicked)) == 3
        for operator in OPERATORS:
            for first, second in all_moves(operator, size):
                move = Move(operator, first, second, 0.0, 0)
                assert edges(apply_move(kicked, move)) != edges(tour)
    with pytest.raises(ValueError, match="at least"):
        kick(np.arange(5), rng)
