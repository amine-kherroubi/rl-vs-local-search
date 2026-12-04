"""Shared finite-horizon environment for agents and search baselines."""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tsp_rl.instances import (
    distance_matrix,
    generate_instance,
    nearest_neighbor_tour,
    tour_length,
)
from tsp_rl.operators import OPERATORS, TOLERANCE, apply_move, best_move

# Iterations summed in the observation's recent gain of each operator.
GAIN_WINDOW = 10


class TSPEnv(gym.Env):
    """Choose one full neighborhood per step; finish after the fixed budget."""

    metadata = {"render_modes": []}

    def __init__(
        self, sizes: tuple[int, ...] = (20, 35, 50), budget: int = 200
    ) -> None:
        super().__init__()
        if not sizes or min(sizes) < 4 or budget < 1:
            raise ValueError("Sizes must be >= 4 and budget must be positive")
        self.sizes = sizes
        self.budget = budget
        self.action_space = spaces.Discrete(len(OPERATORS))
        # Length, last and recent gain per operator, and iterations left.
        self.observation_space = spaces.Box(
            0.0, np.inf, shape=(2 * len(OPERATORS) + 2,), dtype=np.float32
        )
        self.coordinates: np.ndarray | None = None
        self.distances: np.ndarray | None = None
        self.tour: np.ndarray | None = None
        self.initial_length = 0.0
        self.length = 0.0
        self.steps = 0
        self.last_gains = np.zeros(len(OPERATORS), dtype=np.float64)
        self.recent_gains: deque[np.ndarray] = deque(maxlen=GAIN_WINDOW)

    def _observation(self) -> np.ndarray:
        recent = (
            np.sum(self.recent_gains, axis=0)
            if self.recent_gains
            else np.zeros(len(OPERATORS))
        )
        return np.asarray(
            [
                self.length / self.initial_length,
                *(self.last_gains / self.initial_length),
                *(recent / self.initial_length),
                (self.budget - self.steps) / self.budget,
            ],
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset to supplied coordinates or a fresh seeded random instance."""
        super().reset(seed=seed)
        if options is not None and "coordinates" in options:
            coordinates = np.asarray(options["coordinates"], dtype=np.float64)
        else:
            size = int(self.np_random.choice(self.sizes))
            coordinates = generate_instance(size, self.np_random)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 4:
            raise ValueError("coordinates must have shape (n, 2), n >= 4")
        if not np.isfinite(coordinates).all():
            raise ValueError("coordinates must be finite")
        self.coordinates = coordinates.copy()
        self.distances = distance_matrix(self.coordinates)
        self.tour = nearest_neighbor_tour(self.distances)
        self.initial_length = tour_length(self.tour, self.distances)
        if self.initial_length <= 0:
            raise ValueError("Tour length must be positive")
        self.length = self.initial_length
        self.steps = 0
        self.last_gains.fill(0)
        self.recent_gains.clear()
        return self._observation(), {"length": self.length, "tour": self.tour.copy()}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Evaluate one neighborhood and apply its best improving move."""
        if self.tour is None or self.distances is None:
            raise RuntimeError("Call reset before step")
        if self.steps >= self.budget:
            raise RuntimeError("Episode has ended")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        index = int(action)
        move = best_move(OPERATORS[index], self.tour, self.distances)
        previous_length = self.length
        applied = move.gain > TOLERANCE
        if applied:
            self.tour = apply_move(self.tour, move)
            self.length = tour_length(self.tour, self.distances)
        reward = previous_length - self.length
        self.last_gains[index] = reward
        gains = np.zeros(len(OPERATORS), dtype=np.float64)
        gains[index] = reward
        self.recent_gains.append(gains)
        self.steps += 1
        return (
            self._observation(),
            reward,
            self.steps == self.budget,
            False,
            {
                "length": self.length,
                "tour": self.tour.copy(),
                "evaluated_moves": move.evaluated,
                "applied": applied,
                "operator": move.operator,
            },
        )
