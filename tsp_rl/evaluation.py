"""Run operator-selection policies through the shared environment."""

import time
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from tsp_rl.baselines import RandomPolicy, TwoOptPolicy, VNDPolicy
from tsp_rl.environment import TSPEnv
from tsp_rl.operators import OPERATORS

if TYPE_CHECKING:
    from stable_baselines3.common.base_class import BaseAlgorithm

BASELINES = ("2opt", "random", "vnd")
METHODS = (*BASELINES, "dqn")


class Policy(Protocol):
    """Pick an operator each iteration and hear whether it improved the tour."""

    def choose(self, observation: np.ndarray) -> int:
        """Return the action for the next iteration."""

    def update(self, improved: bool) -> None:
        """Record whether the last action improved the tour."""


class ModelPolicy:
    """Act greedily with a trained Stable-Baselines3 model."""

    def __init__(self, model: "BaseAlgorithm") -> None:
        self.model = model

    def choose(self, observation: np.ndarray) -> int:
        """Return the model's deterministic action."""
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)

    def update(self, improved: bool) -> None:
        """Accept an outcome without changing the trained model."""


def make_policy(
    method: str, rng: np.random.Generator, model: "BaseAlgorithm | None" = None
) -> Policy:
    """Build the policy for a method; only the random policy draws from ``rng``."""
    if method == "2opt":
        return TwoOptPolicy()
    if method == "random":
        return RandomPolicy(rng)
    if method == "vnd":
        return VNDPolicy()
    if method == "dqn":
        if model is None:
            raise ValueError("The dqn method needs a trained model")
        return ModelPolicy(model)
    raise ValueError(f"Unknown method: {method}")


def gap_percent(length: float, reference_length: float) -> float:
    """Return how far a tour length lies above the reference, in percent."""
    return 100 * (length - reference_length) / reference_length


def evaluate_episode(
    coordinates: np.ndarray, policy: Policy, reference_length: float, budget: int
) -> list[dict[str, Any]]:
    """Run one policy through the shared environment for every budgeted step."""
    env = TSPEnv(sizes=(len(coordinates),), budget=budget)
    observation, initial = env.reset(options={"coordinates": coordinates})
    rows = []
    evaluated = 0
    start = time.perf_counter()
    for iteration in range(1, budget + 1):
        action = policy.choose(observation)
        observation, _, terminated, truncated, info = env.step(action)
        policy.update(info["applied"])
        evaluated += info["evaluated_moves"]
        rows.append(
            {
                "iteration": iteration,
                "starting_length": initial["length"],
                "length": info["length"],
                "reference_length": reference_length,
                "gap_percent": gap_percent(info["length"], reference_length),
                "evaluated_moves": info["evaluated_moves"],
                "cumulative_evaluated_moves": evaluated,
                "elapsed_seconds": time.perf_counter() - start,
                "operator": info["operator"],
                "applied": info["applied"],
            }
        )
        if terminated != (iteration == budget) or truncated:
            raise RuntimeError("Environment violated the iteration budget")
    return rows


def first_local_optimum_iteration(
    rows: list[dict[str, Any]], method: str
) -> int | None:
    """Find the first step proving no move improves the current tour."""
    if method == "2opt":
        required = {"2opt"}
    elif method in ("random", "vnd"):
        required = set(OPERATORS)
    else:
        raise ValueError(f"No local-optimum rule for method: {method}")
    failed: set[str] = set()
    for row in rows:
        if row["applied"]:
            failed.clear()
        else:
            failed.add(row["operator"])
            if required <= failed:
                return row["iteration"]
    return None
