"""Classical policies using the same environment as learned agents."""

import numpy as np

from tsp_rl.operators import OPERATORS

TWO_OPT = OPERATORS.index("2opt")


class TwoOptPolicy:
    """Always select the best-improvement 2-opt neighborhood."""

    def choose(self, observation: np.ndarray) -> int:
        """Return the 2-opt action."""
        return TWO_OPT

    def update(self, changed: bool) -> None:
        """Accept an outcome without changing this fixed policy."""


class RandomPolicy:
    """Choose each neighborhood with equal probability."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def choose(self, observation: np.ndarray) -> int:
        """Draw one action from the supplied generator."""
        return int(self.rng.integers(len(OPERATORS)))

    def update(self, changed: bool) -> None:
        """Accept an outcome without changing this random policy."""


class VNDPolicy:
    """Try 2-opt, relocate, then swap; restart whenever the tour changes."""

    def __init__(self) -> None:
        self.operator = TWO_OPT

    def choose(self, observation: np.ndarray) -> int:
        """Return the current neighborhood."""
        return self.operator

    def update(self, changed: bool) -> None:
        """Advance after a failure; restart after an improvement or a kick."""
        if changed:
            self.operator = TWO_OPT
        else:
            self.operator = min(self.operator + 1, len(OPERATORS) - 1)
