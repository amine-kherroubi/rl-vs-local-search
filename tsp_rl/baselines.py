"""Classical policies using the same environment as learned agents."""

import numpy as np

from tsp_rl.operators import OPERATORS

TWO_OPT = OPERATORS.index("2opt")


class TwoOptPolicy:
    """Always select the best-improvement 2-opt neighborhood."""

    def choose(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Return the 2-opt action."""
        return TWO_OPT

    def update(self, changed: bool) -> None:
        """Accept an outcome without changing this fixed policy."""


class RandomPolicy:
    """Choose each neighborhood with equal probability."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def choose(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Draw one action from the supplied generator."""
        return int(self.rng.integers(len(OPERATORS)))

    def update(self, changed: bool) -> None:
        """Accept an outcome without changing this random policy."""


class VNDPolicy:
    """Try 2-opt, relocate, then swap; restart whenever the tour changes."""

    def __init__(self) -> None:
        self.operator = TWO_OPT

    def choose(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Return the current neighborhood."""
        return self.operator

    def update(self, changed: bool) -> None:
        """Advance after a failure; restart after an improvement or a kick."""
        if changed:
            self.operator = TWO_OPT
        else:
            self.operator = min(self.operator + 1, len(OPERATORS) - 1)


class RandomMovePolicy:
    """Pick an operator uniformly, then one of its allowed moves uniformly.

    The control for the position-choosing agent, as random selection is for the
    operator agents. Drawing the operator first keeps relocate, whose
    neighborhood is about twice as large, from dominating the choice.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def choose(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Draw one allowed move from the supplied generator."""
        # Position-choice actions are numbered operator by operator.
        moves = action_mask.reshape(len(OPERATORS), -1)
        operator = int(self.rng.choice(np.flatnonzero(moves.any(axis=1))))
        move = int(self.rng.choice(np.flatnonzero(moves[operator])))
        return operator * moves.shape[1] + move

    def update(self, changed: bool) -> None:
        """Accept an outcome without changing this random policy."""
