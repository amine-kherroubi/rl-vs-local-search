"""Euclidean TSP instances and deterministic starting tours."""

import numpy as np


def generate_instance(size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw city coordinates uniformly from the unit square."""
    if size < 4:
        raise ValueError("A TSP instance needs at least four cities")
    return rng.random((size, 2))


def instance_coordinates(size: int, index: int, split_seed: int) -> np.ndarray:
    """Generate instance ``index`` of a split, independently of evaluation order."""
    rng = np.random.default_rng(np.random.SeedSequence((split_seed, size, index)))
    return generate_instance(size, rng)


def distance_matrix(coordinates: np.ndarray) -> np.ndarray:
    """Return pairwise Euclidean distances."""
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    return np.linalg.norm(differences, axis=2)


def tour_length(tour: np.ndarray, distances: np.ndarray) -> float:
    """Measure a closed tour."""
    return float(distances[tour, np.roll(tour, -1)].sum())


def nearest_neighbor_tour(distances: np.ndarray) -> np.ndarray:
    """Build a tour from city zero, breaking ties by city index."""
    size = len(distances)
    tour = np.empty(size, dtype=np.int64)
    visited = np.zeros(size, dtype=bool)
    current = 0
    for position in range(size):
        tour[position] = current
        visited[current] = True
        if position + 1 < size:
            choices = np.where(visited, np.inf, distances[current])
            current = int(np.argmin(choices))
    return tour
