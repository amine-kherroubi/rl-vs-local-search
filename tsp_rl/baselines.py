"""Classical policies using the same environment as learned agents."""

import numpy as np

from tsp_rl.operators import OPERATORS


class TwoOptPolicy:
    """Always select the best-improvement 2-opt neighborhood."""

    def choose(self) -> int:
        """Return the 2-opt action."""
        return 0

    def update(self, improved: bool) -> None:
        """Accept an outcome without changing this fixed policy."""


class RandomPolicy:
    """Choose each neighborhood with equal probability."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def choose(self) -> int:
        """Draw one action from the supplied generator."""
        return int(self.rng.integers(len(OPERATORS)))

    def update(self, improved: bool) -> None:
        """Accept an outcome without changing this random policy."""


class VNDPolicy:
    """Try 2-opt, relocate, then swap; restart after an improvement."""

    def __init__(self):
        self.operator = 0

    def choose(self) -> int:
        """Return the current neighborhood."""
        return self.operator

    def update(self, improved: bool) -> None:
        """Advance after failure and restart after improvement."""
        self.operator = 0 if improved else min(self.operator + 1, len(OPERATORS) - 1)


class PositionRandomPolicy:
    """Choose uniformly among structurally valid (operator, first, second) actions."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def choose(self, mask: np.ndarray) -> int:
        """Sample one valid action index from the current boolean mask."""
        valid = np.flatnonzero(mask)
        return int(valid[int(self.rng.integers(len(valid)))])
