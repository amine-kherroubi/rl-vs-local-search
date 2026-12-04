"""Run operator-selection policies through the shared environment."""

import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from tsp_rl.baselines import RandomMovePolicy, RandomPolicy, TwoOptPolicy, VNDPolicy
from tsp_rl.environment import make_env
from tsp_rl.operators import OPERATORS

if TYPE_CHECKING:
    from stable_baselines3.common.base_class import BaseAlgorithm

# Baselines that choose a whole neighborhood per iteration, as the operator
# agents do.
BASELINES = ("2opt", "random", "vnd")
# Baselines that choose a single move per iteration, as the position agent does.
POSITION_BASELINES = ("random_move",)
# Algorithms whose policy acts only among the actions the environment allows.
MASKED_ALGORITHMS = frozenset({"maskable_ppo"})
# Appended to an instance's seed so the random policy and the kicks draw from
# separate streams that do not depend on the order in which methods run.
POLICY_STREAM = 9001
KICK_STREAM = 9002


class Policy(Protocol):
    """Pick an action each iteration and hear whether the tour changed."""

    def choose(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Return the action for the next iteration, among allowed actions."""

    def update(self, changed: bool) -> None:
        """Record whether the last step improved or kicked the tour."""


class ModelPolicy:
    """Act greedily with a trained Stable-Baselines3 model."""

    def __init__(self, model: "BaseAlgorithm", *, masked: bool = False) -> None:
        self.model = model
        self.masked = masked

    def choose(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Return the model's deterministic action, among allowed ones if masked."""
        if self.masked:
            action, _ = self.model.predict(
                observation, deterministic=True, action_masks=action_mask
            )
        else:
            action, _ = self.model.predict(observation, deterministic=True)
        return int(action)

    def update(self, changed: bool) -> None:
        """Accept an outcome without changing the trained model."""


def algorithm_class(name: str) -> type["BaseAlgorithm"]:
    """Return the Stable-Baselines3 class of a configured algorithm."""
    # Imported here so that baseline-only runs never load PyTorch.
    if name == "maskable_ppo":
        from sb3_contrib import MaskablePPO

        return MaskablePPO
    from stable_baselines3 import DQN, PPO

    classes = {"dqn": DQN, "ppo": PPO}
    if name not in classes:
        raise ValueError(f"Unknown algorithm: {name}")
    return classes[name]


def make_policy(
    method: str,
    rng: np.random.Generator,
    model: "BaseAlgorithm | None" = None,
    *,
    masked: bool = False,
) -> Policy:
    """Build a baseline by name, or wrap an agent's trained model."""
    if method == "2opt":
        return TwoOptPolicy()
    if method == "random":
        return RandomPolicy(rng)
    if method == "vnd":
        return VNDPolicy()
    if method == "random_move":
        return RandomMovePolicy(rng)
    if model is None:
        raise ValueError(f"{method} is not a baseline, so it needs a trained model")
    return ModelPolicy(model, masked=masked)


def method_operators(method: str) -> frozenset[str]:
    """Return the operators a method chooses from: 2-opt alone, or all of them."""
    return frozenset({"2opt"}) if method == "2opt" else frozenset(OPERATORS)


def env_options(
    method: str, *, extended_state: bool, kicks: bool, positions: int | None = None
) -> dict[str, Any]:
    """Return a method's environment options.

    In the kick setting each method kicks once all of its own operators have
    failed on the current tour, so 2-opt local search never wastes a step
    waiting for neighborhoods it does not use. ``positions`` selects the
    position-choice environment, padded to that many cities.
    """
    return {
        "extended_state": extended_state,
        "kick_operators": method_operators(method) if kicks else None,
        "positions": positions,
    }


def method_env_options(
    method: str, agents: dict[str, dict], *, kicks: bool, max_size: int
) -> dict[str, Any]:
    """Return the environment options of a baseline or of a configured agent.

    Position-choice methods pad their state to ``max_size`` cities, the largest
    training size, so one trained policy serves every test size.
    """
    agent = agents.get(method)
    if agent is None:
        extended_state, positions = False, method in POSITION_BASELINES
    else:
        extended_state, positions = agent["extended_state"], agent["positions"]
    return env_options(
        method,
        extended_state=extended_state,
        kicks=kicks,
        positions=max_size if positions else None,
    )


def policy_rng(split_seed: int, size: int, index: int) -> np.random.Generator:
    """Seed the random policy per instance, independently of method order."""
    return np.random.default_rng(
        np.random.SeedSequence((split_seed, size, index, POLICY_STREAM))
    )


def episode_seed(split_seed: int, size: int, index: int) -> int:
    """Seed an instance's kicks, so every method draws from the same stream."""
    sequence = np.random.SeedSequence((split_seed, size, index, KICK_STREAM))
    return int(sequence.generate_state(1)[0])


def gap_percent(length: float, reference_length: float) -> float:
    """Return how far a tour length lies above the reference, in percent."""
    return 100 * (length - reference_length) / reference_length


def evaluate_episode(
    coordinates: np.ndarray,
    policy: Policy,
    reference_length: float,
    budget: int,
    *,
    extended_state: bool = False,
    kick_operators: frozenset[str] | None = None,
    positions: int | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Run one policy through the shared environment for every budgeted step.

    The gap is that of the best tour found so far, which is the current tour
    unless the episode kicks.
    """
    if kick_operators is not None and seed is None:
        raise ValueError("Kicks are random: pass a seed to repeat the episode")
    env = make_env(
        (len(coordinates),),
        budget,
        extended_state=extended_state,
        kick_operators=kick_operators,
        positions=positions,
    )
    observation, initial = env.reset(seed=seed, options={"coordinates": coordinates})
    rows = []
    evaluated = 0
    start = time.perf_counter()
    for iteration in range(1, budget + 1):
        action = policy.choose(observation, env.action_masks())
        observation, _, terminated, truncated, info = env.step(action)
        policy.update(info["applied"] or info["kicked"])
        evaluated += info["evaluated_moves"]
        rows.append(
            {
                "iteration": iteration,
                "starting_length": initial["length"],
                "length": info["length"],
                "best_length": info["best_length"],
                "reference_length": reference_length,
                "gap_percent": gap_percent(info["best_length"], reference_length),
                "evaluated_moves": info["evaluated_moves"],
                "cumulative_evaluated_moves": evaluated,
                "elapsed_seconds": time.perf_counter() - start,
                "operator": info["operator"],
                "applied": info["applied"],
                "kicked": info["kicked"],
            }
        )
        if terminated != (iteration == budget) or truncated:
            raise RuntimeError("Environment violated the iteration budget")
    return rows


def _failed_before_each_step(
    rows: list[dict[str, Any]],
) -> Iterator[tuple[dict[str, Any], frozenset[str]]]:
    """Pair each step with the operators that already failed on its starting tour."""
    failed: set[str] = set()
    for row in rows:
        yield row, frozenset(failed)
        if row["applied"] or row["kicked"]:
            failed.clear()
        else:
            failed.add(row["operator"])


def first_local_optimum_iteration(
    rows: list[dict[str, Any]], method: str
) -> int | None:
    """Find the first step proving no move of the method improves its tour."""
    required = method_operators(method)
    for row, failed in _failed_before_each_step(rows):
        if not row["applied"] and required <= failed | {row["operator"]}:
            return row["iteration"]
    return None


def wasted_actions(rows: list[dict[str, Any]], method: str) -> tuple[int, int]:
    """Count steps that rerun an operator which already failed on the same tour.

    Every operator scans its whole neighborhood deterministically, so such a step
    is a certain no-op: a "wasted action" in Kallestad's thesis. It is avoidable
    while some operator of the method has not yet failed on that tour. Returns the
    wasted and the avoidable counts.
    """
    required = method_operators(method)
    wasted = avoidable = 0
    for row, failed in _failed_before_each_step(rows):
        if row["operator"] not in failed:
            continue
        if row["applied"]:
            raise ValueError("An operator improved a tour on which it had failed")
        wasted += 1
        if not required <= failed:
            avoidable += 1
    return wasted, avoidable
