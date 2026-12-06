"""Position-choosing finite-horizon environment for the advanced extension."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tsp_rl.instances import (
    distance_matrix,
    generate_instance,
    nearest_neighbor_tour,
    tour_length,
)
from tsp_rl.operators import OPERATORS, TOLERANCE, Move, apply_move, move_gain


def build_action_table(max_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all canonical (operator_id, first, second) moves up to max_size."""
    if max_size < 4:
        raise ValueError("max_size must be at least 4")
    two_first, two_second = np.triu_indices(max_size, k=2)
    two_valid = ~((two_first == 0) & (two_second == max_size - 1))
    two_first, two_second = two_first[two_valid], two_second[two_valid]

    rel_first = np.repeat(np.arange(max_size), max_size)
    rel_second = np.tile(np.arange(max_size), max_size)
    rel_valid = rel_second != rel_first
    rel_first, rel_second = rel_first[rel_valid], rel_second[rel_valid]

    swap_first, swap_second = np.triu_indices(max_size, k=1)

    op_ids = np.concatenate(
        [
            np.full(len(two_first), 0, dtype=np.int64),
            np.full(len(rel_first), 1, dtype=np.int64),
            np.full(len(swap_first), 2, dtype=np.int64),
        ]
    )
    firsts = np.concatenate([two_first, rel_first, swap_first]).astype(np.int64)
    seconds = np.concatenate([two_second, rel_second, swap_second]).astype(np.int64)
    return op_ids, firsts, seconds


class PositionTSPEnv(gym.Env):
    """Choose both the operator and tour positions for a single candidate move."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        sizes: tuple[int, ...] = tuple(range(20, 51)),
        max_size: int = 50,
        budget: int = 200,
        accept_non_improving: bool = False,
    ):
        super().__init__()
        if not sizes or min(sizes) < 4 or max(sizes) > max_size or budget < 1:
            raise ValueError(
                "sizes must lie in [4, max_size] and budget must be positive"
            )
        self.sizes = sizes
        self.max_size = max_size
        self.budget = budget
        self.accept_non_improving = accept_non_improving
        self.op_ids, self.firsts, self.seconds = build_action_table(max_size)
        self.action_space = spaces.Discrete(len(self.op_ids))
        self.observation_space = spaces.Box(
            0.0, np.inf, shape=(5 * max_size + 3,), dtype=np.float32
        )
        self._mask_cache: dict[int, np.ndarray] = {
            size: self._compute_mask(size) for size in sizes
        }
        self._failed_on_tour = np.zeros(len(self.op_ids), dtype=bool)
        self.coordinates: np.ndarray | None = None
        self.distances: np.ndarray | None = None
        self.tour: np.ndarray | None = None
        self.best_tour: np.ndarray | None = None
        self.initial_length = 0.0
        self.length = 0.0
        self.best_length = 0.0
        self.steps = 0

    def _compute_mask(self, size: int) -> np.ndarray:
        is_2opt = self.op_ids == 0
        is_relocate = self.op_ids == 1
        is_swap = self.op_ids == 2
        valid_2opt = (
            is_2opt
            & (self.seconds < size)
            & ~((self.firsts == 0) & (self.seconds == size - 1))
        )
        valid_relocate = (
            is_relocate
            & (self.firsts < size)
            & (self.seconds < size)
            & (self.seconds != (self.firsts - 1) % size)
        )
        valid_swap = is_swap & (self.seconds < size)
        return (valid_2opt | valid_relocate | valid_swap).astype(bool)

    def action_masks(self) -> np.ndarray:
        """Return valid moves for the active size, excluding repeats on unchanged tours."""
        if self.tour is None:
            raise RuntimeError("Call reset before action_masks")
        size = len(self.tour)
        if size not in self._mask_cache:
            self._mask_cache[size] = self._compute_mask(size)
        base_mask = self._mask_cache[size]
        mask = base_mask & ~self._failed_on_tour
        return mask if mask.any() else base_mask

    def _observation(self) -> np.ndarray:
        assert self.coordinates is not None
        assert self.distances is not None
        assert self.tour is not None
        size = len(self.tour)
        features = np.zeros((self.max_size, 5), dtype=np.float32)
        ordered = self.tour
        prev_nodes = np.roll(ordered, 1)
        next_nodes = np.roll(ordered, -1)
        features[:size, 0:2] = self.coordinates[ordered]
        features[:size, 2] = self.distances[prev_nodes, ordered]
        features[:size, 3] = self.distances[ordered, next_nodes]
        features[:size, 4] = 1.0
        scalars = np.asarray(
            [
                self.length / self.initial_length,
                self.best_length / self.initial_length,
                (self.budget - self.steps) / self.budget,
            ],
            dtype=np.float32,
        )
        return np.concatenate([features.ravel(), scalars])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reset to supplied coordinates or a fresh seeded random instance."""
        super().reset(seed=seed)
        if options is not None and "coordinates" in options:
            coordinates = np.asarray(options["coordinates"], dtype=np.float64)
        else:
            size = int(self.np_random.choice(self.sizes))
            coordinates = generate_instance(size, self.np_random)
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or not (4 <= len(coordinates) <= self.max_size)
        ):
            raise ValueError(
                f"coordinates must have shape (n, 2), 4 <= n <= {self.max_size}"
            )
        if not np.isfinite(coordinates).all():
            raise ValueError("coordinates must be finite")
        self.coordinates = coordinates.copy()
        self.distances = distance_matrix(self.coordinates)
        self.tour = nearest_neighbor_tour(self.distances)
        self.initial_length = tour_length(self.tour, self.distances)
        if self.initial_length <= 0:
            raise ValueError("Tour length must be positive")
        self.length = self.initial_length
        self.best_length = self.initial_length
        self.best_tour = self.tour.copy()
        self.steps = 0
        self._failed_on_tour.fill(False)
        return self._observation(), {
            "length": self.best_length,
            "current_length": self.length,
            "tour": self.best_tour.copy(),
        }

    def step(self, action: int):
        """Evaluate and optionally apply the single chosen (operator, i, j) move."""
        if self.tour is None or self.distances is None or self.best_tour is None:
            raise RuntimeError("Call reset before step")
        if self.steps >= self.budget:
            raise RuntimeError("Episode has ended")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        index = int(action)
        size = len(self.tour)
        if size not in self._mask_cache:
            self._mask_cache[size] = self._compute_mask(size)
        if not self._mask_cache[size][index]:
            raise ValueError(
                f"Action {index} is structurally invalid for tour size {size}"
            )
        operator = OPERATORS[int(self.op_ids[index])]
        first = int(self.firsts[index])
        second = int(self.seconds[index])
        gain = move_gain(operator, self.tour, self.distances, first, second)
        previous_best = self.best_length
        applied = self.accept_non_improving or gain > TOLERANCE
        if applied:
            self.tour = apply_move(self.tour, Move(operator, first, second, gain, 1))
            self.length = tour_length(self.tour, self.distances)
            self._failed_on_tour.fill(False)
            if self.length < self.best_length - TOLERANCE:
                self.best_length = self.length
                self.best_tour = self.tour.copy()
        else:
            self._failed_on_tour[index] = True
        reward = previous_best - self.best_length
        self.steps += 1
        return (
            self._observation(),
            reward,
            self.steps == self.budget,
            False,
            {
                "length": self.best_length,
                "current_length": self.length,
                "tour": self.best_tour.copy(),
                "evaluated_moves": 1,
                "applied": applied,
                "improved": self.best_length < previous_best,
                "operator": operator,
            },
        )
