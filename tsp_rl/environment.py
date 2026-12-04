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
from tsp_rl.operators import (
    KICK_MIN_SIZE,
    OPERATORS,
    TOLERANCE,
    apply_move,
    best_move,
    kick,
)

# Iterations summed in the observation's recent gain of each operator.
GAIN_WINDOW = 10


class TSPEnv(gym.Env):
    """Choose one full neighborhood per step; finish after the fixed budget.

    The specified state is the tour length, each operator's last and recent
    gains, and the iterations left. ``extended_state`` appends, per operator,
    whether it already failed on the current tour, then the best length found.
    Each operator is deterministic, so rerunning one that failed is a certain
    no-op that the specified state cannot reveal once its gain window empties.

    With ``kick_operators``, the environment kicks the best tour as soon as all
    of those operators have failed on the current tour: iterated local search.
    The reward is the reduction of the best length found, which equals the
    reduction of the current length when there are no kicks.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        sizes: tuple[int, ...] = (20, 35, 50),
        budget: int = 200,
        *,
        extended_state: bool = False,
        kick_operators: frozenset[str] | None = None,
    ) -> None:
        super().__init__()
        if not sizes or min(sizes) < 4 or budget < 1:
            raise ValueError("Sizes must be >= 4 and budget must be positive")
        if kick_operators is not None and not (
            kick_operators and kick_operators <= set(OPERATORS)
        ):
            raise ValueError("kick_operators must be a non-empty set of operators")
        self.sizes = sizes
        self.budget = budget
        self.extended_state = extended_state
        self.kick_mask = (
            None
            if kick_operators is None
            else np.array([operator in kick_operators for operator in OPERATORS])
        )
        self.action_space = spaces.Discrete(len(OPERATORS))
        # Length, last and recent gain per operator, and iterations left; then
        # failure flags and best length when the state is extended.
        features = 2 * len(OPERATORS) + 2
        if extended_state:
            features += len(OPERATORS) + 1
        self.observation_space = spaces.Box(
            0.0, np.inf, shape=(features,), dtype=np.float32
        )
        self.coordinates: np.ndarray | None = None
        self.distances: np.ndarray | None = None
        self.tour: np.ndarray | None = None
        self.best_tour: np.ndarray | None = None
        self.initial_length = 0.0
        self.length = 0.0
        self.best_length = 0.0
        self.steps = 0
        self.last_gains = np.zeros(len(OPERATORS), dtype=np.float64)
        self.recent_gains: deque[np.ndarray] = deque(maxlen=GAIN_WINDOW)
        self.failed = np.zeros(len(OPERATORS), dtype=bool)

    def _observation(self) -> np.ndarray:
        recent = (
            np.sum(self.recent_gains, axis=0)
            if self.recent_gains
            else np.zeros(len(OPERATORS))
        )
        features = [
            self.length / self.initial_length,
            *(self.last_gains / self.initial_length),
            *(recent / self.initial_length),
            (self.budget - self.steps) / self.budget,
        ]
        if self.extended_state:
            features += [*self.failed, self.best_length / self.initial_length]
        return np.asarray(features, dtype=np.float32)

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
        if self.kick_mask is not None and len(coordinates) < KICK_MIN_SIZE:
            raise ValueError(f"Kicks need at least {KICK_MIN_SIZE} cities")
        self.coordinates = coordinates.copy()
        self.distances = distance_matrix(self.coordinates)
        self.tour = nearest_neighbor_tour(self.distances)
        self.initial_length = tour_length(self.tour, self.distances)
        if self.initial_length <= 0:
            raise ValueError("Tour length must be positive")
        self.length = self.initial_length
        self.best_tour = self.tour
        self.best_length = self.initial_length
        self.steps = 0
        self.last_gains.fill(0)
        self.recent_gains.clear()
        self.failed.fill(False)
        return self._observation(), {"length": self.length, "tour": self.tour.copy()}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Evaluate one neighborhood, apply its best improving move, maybe kick."""
        if self.tour is None or self.distances is None:
            raise RuntimeError("Call reset before step")
        if self.steps >= self.budget:
            raise RuntimeError("Episode has ended")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        index = int(action)
        move = best_move(OPERATORS[index], self.tour, self.distances)
        previous_length, previous_best = self.length, self.best_length
        applied = move.gain > TOLERANCE
        if applied:
            self.tour = apply_move(self.tour, move)
            self.length = tour_length(self.tour, self.distances)
            self.failed.fill(False)
            if self.length < self.best_length:
                self.best_tour, self.best_length = self.tour, self.length
        else:
            self.failed[index] = True
        # Gains describe the operator on the current tour, before any kick.
        gain = previous_length - self.length
        self.last_gains[index] = gain
        gains = np.zeros(len(OPERATORS), dtype=np.float64)
        gains[index] = gain
        self.recent_gains.append(gains)
        kicked = self.kick_mask is not None and bool(self.failed[self.kick_mask].all())
        if kicked:
            self.tour = kick(self.best_tour, self.np_random)
            self.length = tour_length(self.tour, self.distances)
            self.failed.fill(False)
        self.steps += 1
        return (
            self._observation(),
            previous_best - self.best_length,
            self.steps == self.budget,
            False,
            {
                "length": self.length,
                "best_length": self.best_length,
                "tour": self.tour.copy(),
                "evaluated_moves": move.evaluated,
                "applied": applied,
                "kicked": kicked,
                "operator": move.operator,
            },
        )
