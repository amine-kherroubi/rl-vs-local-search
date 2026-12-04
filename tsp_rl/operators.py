"""Best-improvement neighborhoods and single moves for symmetric Euclidean TSP.

Moves are addressed by tour positions. Edge ``k`` joins ``tour[k]`` and
``tour[(k + 1) % size]``. Each operator lists its moves for a tour size and
computes the gains of given moves, so a whole neighborhood and a single move
share one gain formula.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# A move must shorten the tour by more than this to count as an improvement, so
# floating-point noise never turns a no-op into a move.
TOLERANCE = 1e-9
# Gains this close to the best are ties, broken by index order, so rounding in
# the vectorized gains cannot change which move wins.
TIE_TOLERANCE = 1e-12
# A kick exchanges two segments of at least two cities between two kept ones.
KICK_MIN_SIZE = 6

Positions = tuple[np.ndarray, np.ndarray]
Neighborhood = tuple[np.ndarray, np.ndarray, np.ndarray]
PositionFunction = Callable[[int], Positions]
GainFunction = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Move:
    """A candidate and the number of moves evaluated to find it."""

    operator: str
    first: int
    second: int
    gain: float
    evaluated: int


def _two_opt_positions(size: int) -> Positions:
    """Pair edges ``first < second`` that share no city."""
    first, second = np.triu_indices(size, k=2)
    # Edges 0 and size - 1 meet at tour[0]: that move only reverses the tour.
    valid = ~((first == 0) & (second == size - 1))
    return first[valid], second[valid]


def _two_opt_gains(
    tour: np.ndarray, distances: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """Reverse positions ``first + 1`` to ``second``, replacing those two edges."""
    size = len(tour)
    a, b = tour[first], tour[(first + 1) % size]
    c, d = tour[second], tour[(second + 1) % size]
    return distances[a, b] + distances[c, d] - distances[a, c] - distances[b, d]


def _relocate_positions(size: int) -> Positions:
    """Pair every city position with every anchor that changes the tour."""
    first = np.repeat(np.arange(size), size)
    second = np.tile(np.arange(size), size)
    # Inserting a city after itself or after its predecessor changes nothing.
    valid = (second != first) & (second != (first - 1) % size)
    return first[valid], second[valid]


def _relocate_gains(
    tour: np.ndarray, distances: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """Move the city at position ``first`` to just after position ``second``."""
    size = len(tour)
    previous = tour[(first - 1) % size]
    city = tour[first]
    following = tour[(first + 1) % size]
    anchor = tour[second]
    after_anchor = tour[(second + 1) % size]
    return (
        distances[previous, city]
        + distances[city, following]
        + distances[anchor, after_anchor]
        - distances[previous, following]
        - distances[anchor, city]
        - distances[city, after_anchor]
    )


def _city_after_swap(
    positions: np.ndarray, tour: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """Return the city at each position once each pair of cities is exchanged."""
    return np.where(
        positions == first[:, None],
        tour[second, None],
        np.where(positions == second[:, None], tour[first, None], tour[positions]),
    )


def _swap_positions(size: int) -> Positions:
    """Pair every two positions ``first < second``."""
    first, second = np.triu_indices(size, k=1)
    return first, second


def _swap_gains(
    tour: np.ndarray, distances: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """Exchange the cities at positions ``first`` and ``second``."""
    size = len(tour)
    # A swap changes the edges entering and leaving both swapped positions.
    edge_starts = np.stack(
        ((first - 1) % size, first, (second - 1) % size, second), axis=1
    )
    edge_ends = (edge_starts + 1) % size
    # Adjacent swaps share an edge; count each affected edge once.
    unique = np.ones(edge_starts.shape, dtype=bool)
    for column in range(1, 4):
        unique[:, column] = ~np.any(
            edge_starts[:, column, None] == edge_starts[:, :column], axis=1
        )
    old_start, old_end = tour[edge_starts], tour[edge_ends]
    new_start = _city_after_swap(edge_starts, tour, first, second)
    new_end = _city_after_swap(edge_ends, tour, first, second)
    return np.sum(
        (distances[old_start, old_end] - distances[new_start, new_end]) * unique,
        axis=1,
    )


_OPERATORS: dict[str, tuple[PositionFunction, GainFunction]] = {
    "2opt": (_two_opt_positions, _two_opt_gains),
    "relocate": (_relocate_positions, _relocate_gains),
    "swap": (_swap_positions, _swap_gains),
}
# Environment action i applies OPERATORS[i].
OPERATORS = tuple(_OPERATORS)


def _functions(operator: str) -> tuple[PositionFunction, GainFunction]:
    """Return an operator's move list and gain formula."""
    if operator not in _OPERATORS:
        raise ValueError(f"Unknown operator: {operator}")
    return _OPERATORS[operator]


def move_positions(operator: str, size: int) -> Positions:
    """Return the positions of every move that changes a tour, in index order."""
    positions, _ = _functions(operator)
    return positions(size)


def neighborhood(
    operator: str, tour: np.ndarray, distances: np.ndarray
) -> Neighborhood:
    """Return the positions and gain of every candidate move, in index order."""
    positions, gains = _functions(operator)
    first, second = positions(len(tour))
    return first, second, gains(tour, distances, first, second)


def evaluate_move(
    operator: str, tour: np.ndarray, distances: np.ndarray, first: int, second: int
) -> Move:
    """Evaluate one move, given by positions that ``move_positions`` lists."""
    _, gains = _functions(operator)
    gain = gains(tour, distances, np.array([first]), np.array([second]))
    return Move(operator, first, second, float(gain[0]), 1)


def best_move(operator: str, tour: np.ndarray, distances: np.ndarray) -> Move:
    """Find the first largest-gain move in a complete neighborhood."""
    first, second, gains = neighborhood(operator, tour, distances)
    index = _best_index(gains)
    return Move(
        operator, int(first[index]), int(second[index]), float(gains[index]), len(gains)
    )


def _best_index(gains: np.ndarray) -> int:
    """Choose the first numerical tie without masking a real improvement."""
    maximum = float(gains.max())
    tied = gains >= maximum - TIE_TOLERANCE
    # A tie that does not clear TOLERANCE would be a no-op, so it must not win
    # over a tied move that does.
    if maximum > TOLERANCE:
        tied &= gains > TOLERANCE
    return int(np.flatnonzero(tied)[0])


def apply_move(tour: np.ndarray, move: Move) -> np.ndarray:
    """Return a new tour after applying a move."""
    first, second = move.first, move.second
    if move.operator == "2opt":
        result = tour.copy()
        result[first + 1 : second + 1] = tour[first + 1 : second + 1][::-1]
        return result
    if move.operator == "relocate":
        # Deleting the city shifts the anchor left when it came after the city.
        anchor = second if second < first else second - 1
        return np.insert(np.delete(tour, first), anchor + 1, tour[first])
    if move.operator == "swap":
        result = tour.copy()
        result[[first, second]] = tour[[second, first]]
        return result
    raise ValueError(f"Unknown operator: {move.operator}")


def kick(tour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Perturb a tour by exchanging two adjacent random segments: A B C D -> A C B D.

    B and C hold at least two cities each, so the three new edges share no city
    and no single 2-opt, relocate or swap move can restore the tour.
    """
    size = len(tour)
    if size < KICK_MIN_SIZE:
        raise ValueError(f"A kick needs at least {KICK_MIN_SIZE} cities")
    # Distinct cuts in 1..size-3, shifted by 0, 1, 2, leave gaps of at least two.
    cuts = rng.choice(np.arange(1, size - 2), size=3, replace=False)
    first, second, third = np.sort(cuts) + np.arange(3)
    return np.concatenate(
        (tour[:first], tour[second:third], tour[first:second], tour[third:])
    )
