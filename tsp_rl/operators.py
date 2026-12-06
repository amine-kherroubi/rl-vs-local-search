"""Best-improvement neighborhoods for symmetric Euclidean TSP."""

from dataclasses import dataclass

import numpy as np


OPERATORS = ("2opt", "relocate", "swap")
TOLERANCE = 1e-9
TIE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Move:
    """A candidate and the number of moves evaluated to find it."""

    operator: str
    first: int
    second: int
    gain: float
    evaluated: int


def valid_move_pairs(operator: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all structurally valid (first, second) index pairs in canonical order."""
    if operator == "2opt":
        first, second = np.triu_indices(size, k=2)
        valid = ~((first == 0) & (second == size - 1))
        return first[valid], second[valid]
    if operator == "relocate":
        first = np.repeat(np.arange(size), size)
        second = np.tile(np.arange(size), size)
        valid = (second != first) & (second != (first - 1) % size)
        return first[valid], second[valid]
    if operator == "swap":
        return np.triu_indices(size, k=1)
    raise ValueError(f"Unknown operator: {operator}")


def _compute_gains(
    operator: str,
    tour: np.ndarray,
    distances: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    """Compute exact tour-length reductions for candidate index arrays."""
    size = len(tour)
    if operator == "2opt":
        a, b = tour[first], tour[(first + 1) % size]
        c, d = tour[second], tour[(second + 1) % size]
        return distances[a, b] + distances[c, d] - distances[a, c] - distances[b, d]
    if operator == "relocate":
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
    if operator == "swap":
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
        new_start = np.where(
            edge_starts == first[:, None],
            tour[second, None],
            np.where(edge_starts == second[:, None], tour[first, None], old_start),
        )
        new_end = np.where(
            edge_ends == first[:, None],
            tour[second, None],
            np.where(edge_ends == second[:, None], tour[first, None], old_end),
        )
        return np.sum(
            (distances[old_start, old_end] - distances[new_start, new_end]) * unique,
            axis=1,
        )
    raise ValueError(f"Unknown operator: {operator}")


def _is_valid_pair(operator: str, size: int, first: int, second: int) -> bool:
    """Check whether (first, second) is structurally valid for a tour of length size."""
    if not (0 <= first < size and 0 <= second < size):
        return False
    if operator == "2opt":
        return second >= first + 2 and (first, second) != (0, size - 1)
    if operator == "relocate":
        return second != first and second != (first - 1) % size
    if operator == "swap":
        return second > first
    raise ValueError(f"Unknown operator: {operator}")


def move_gain(
    operator: str, tour: np.ndarray, distances: np.ndarray, first: int, second: int
) -> float:
    """Return the exact tour-length reduction for a single valid (first, second) move."""
    size = len(tour)
    if not _is_valid_pair(operator, size, first, second):
        raise ValueError(f"Invalid {operator} pair ({first}, {second}) for size {size}")
    gains = _compute_gains(
        operator,
        tour,
        distances,
        np.asarray([first], dtype=np.int64),
        np.asarray([second], dtype=np.int64),
    )
    return float(gains[0])


def best_move(operator: str, tour: np.ndarray, distances: np.ndarray) -> Move:
    """Find the first largest-gain move in a complete neighborhood."""
    first, second = valid_move_pairs(operator, len(tour))
    gains = _compute_gains(operator, tour, distances, first, second)
    index = _best_index(gains)
    return Move(
        operator, int(first[index]), int(second[index]), float(gains[index]), len(gains)
    )


def _best_index(gains: np.ndarray) -> int:
    """Choose the first numerical tie without masking a real improvement."""
    maximum = float(gains.max())
    tied = gains >= maximum - TIE_TOLERANCE
    if maximum > TOLERANCE:
        tied &= gains > TOLERANCE
    return int(np.flatnonzero(tied)[0])


def apply_move(tour: np.ndarray, move: Move) -> np.ndarray:
    """Return a new tour after applying a move."""
    result = tour.copy()
    first, second = move.first, move.second
    if move.operator == "2opt":
        result[first + 1 : second + 1] = result[first + 1 : second + 1][::-1]
    elif move.operator == "relocate":
        city, anchor = int(result[first]), int(result[second])
        remainder = [int(value) for value in result if value != city]
        remainder.insert(remainder.index(anchor) + 1, city)
        result = np.asarray(remainder, dtype=np.int64)
    elif move.operator == "swap":
        result[first], result[second] = result[second], result[first]
    else:
        raise ValueError(f"Unknown operator: {move.operator}")
    return result
