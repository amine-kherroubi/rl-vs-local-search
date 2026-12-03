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


def best_move(operator: str, tour: np.ndarray, distances: np.ndarray) -> Move:
    """Find the first largest-gain move in a complete neighborhood."""
    size = len(tour)
    if operator == "2opt":
        first, second = np.triu_indices(size, k=2)
        valid = ~((first == 0) & (second == size - 1))
        first, second = first[valid], second[valid]
        a, b = tour[first], tour[(first + 1) % size]
        c, d = tour[second], tour[(second + 1) % size]
        gains = distances[a, b] + distances[c, d] - distances[a, c] - distances[b, d]
    elif operator == "relocate":
        first = np.repeat(np.arange(size), size)
        second = np.tile(np.arange(size), size)
        valid = (second != first) & (second != (first - 1) % size)
        first, second = first[valid], second[valid]
        previous = tour[(first - 1) % size]
        city = tour[first]
        following = tour[(first + 1) % size]
        anchor = tour[second]
        after_anchor = tour[(second + 1) % size]
        gains = (
            distances[previous, city]
            + distances[city, following]
            + distances[anchor, after_anchor]
            - distances[previous, following]
            - distances[anchor, city]
            - distances[city, after_anchor]
        )
    elif operator == "swap":
        first, second = np.triu_indices(size, k=1)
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
        gains = np.sum(
            (distances[old_start, old_end] - distances[new_start, new_end]) * unique,
            axis=1,
        )
    else:
        raise ValueError(f"Unknown operator: {operator}")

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
