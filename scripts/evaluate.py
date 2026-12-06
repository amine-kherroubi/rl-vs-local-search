"""Evaluate policies on fixed, disjoint TSP instances."""

import argparse
import csv
import time
import tomllib
from pathlib import Path

import numpy as np

from tsp_rl.baselines import (
    PositionRandomPolicy,
    RandomPolicy,
    TwoOptPolicy,
    VNDPolicy,
)
from tsp_rl.environment import TSPEnv
from tsp_rl.instances import generate_instance
from tsp_rl.operators import OPERATORS
from tsp_rl.position_env import PositionTSPEnv
from tsp_rl.reference import ReferenceCache, coordinate_key

FIELDNAMES = (
    "split",
    "size",
    "instance",
    "instance_key",
    "method",
    "training_seed",
    "iteration",
    "starting_length",
    "length",
    "reference_length",
    "gap_percent",
    "evaluated_moves",
    "cumulative_evaluated_moves",
    "elapsed_seconds",
    "operator",
    "applied",
)
PILOT_FIELDS = (
    "split",
    "size",
    "instance",
    "method",
    "first_local_optimum_iteration",
    "reached_within_budget",
    "final_gap_percent",
)


def instance_coordinates(size: int, index: int, split_seed: int) -> np.ndarray:
    """Generate an instance independently of evaluation order."""
    rng = np.random.default_rng(np.random.SeedSequence((split_seed, size, index)))
    return generate_instance(size, rng)


def evaluate_episode(
    coordinates: np.ndarray,
    method: str,
    reference_length: float,
    budget: int,
    rng: np.random.Generator,
    model=None,
    max_size: int = 50,
    accept_non_improving: bool = False,
) -> list[dict]:
    """Run one policy through the shared environment for every budgeted step."""
    is_position = method in ("position_random", "position_ppo")
    if is_position:
        env = PositionTSPEnv(
            sizes=(len(coordinates),),
            max_size=max_size,
            budget=budget,
            accept_non_improving=accept_non_improving,
        )
    else:
        env = TSPEnv(sizes=(len(coordinates),), budget=budget)
    observation, initial = env.reset(options={"coordinates": coordinates})
    if method == "2opt":
        policy = TwoOptPolicy()
    elif method == "random":
        policy = RandomPolicy(rng)
    elif method == "vnd":
        policy = VNDPolicy()
    elif method == "position_random":
        policy = PositionRandomPolicy(rng)
    elif method in ("dqn", "ppo", "position_ppo") and model is not None:
        policy = None
    else:
        raise ValueError(f"Unknown method or missing model: {method}")
    rows = []
    evaluated = 0
    start = time.perf_counter()
    for iteration in range(1, budget + 1):
        if method == "position_ppo":
            action, _ = model.predict(
                observation, deterministic=True, action_masks=env.action_masks()
            )
            action = int(action)
        elif method == "position_random":
            action = policy.choose(env.action_masks())
        elif policy is None:
            action, _ = model.predict(observation, deterministic=True)
            action = int(action)
        else:
            action = policy.choose()
        observation, _, terminated, truncated, info = env.step(action)
        if policy is not None and hasattr(policy, "update"):
            policy.update(info["applied"])
        evaluated += info["evaluated_moves"]
        rows.append(
            {
                "iteration": iteration,
                "starting_length": initial["length"],
                "length": info["length"],
                "reference_length": reference_length,
                "gap_percent": 100
                * (info["length"] - reference_length)
                / reference_length,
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


def first_local_optimum_iteration(rows: list[dict], method: str) -> int | None:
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


def main() -> None:
    """Write per-instance, per-iteration results to CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument(
        "--instances", type=int, help="Override count for a short pilot"
    )
    parser.add_argument("--methods", nargs="+", default=("2opt", "random", "vnd"))
    parser.add_argument(
        "--model", type=Path, help="Model checkpoint for dqn, ppo, or position_ppo"
    )
    parser.add_argument("--training-seed", type=int, help="Seed used for the RL model")
    parser.add_argument(
        "--eval-seeds",
        type=int,
        nargs="+",
        help="Optional rollout seeds (e.g. for multi-seed random controls)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--pilot-summary",
        type=Path,
        help="Write local-optimum counts for validation baselines",
    )
    parser.add_argument(
        "--reference-cache", type=Path, default=Path("results/references.csv")
    )
    args = parser.parse_args()
    if args.pilot_summary is not None:
        if args.split != "validation" or any(
            method not in ("2opt", "random", "vnd") for method in args.methods
        ):
            parser.error("--pilot-summary requires validation baseline methods")
    if args.eval_seeds is not None and any(
        method not in ("random", "position_random") for method in args.methods
    ):
        parser.error("--eval-seeds is only supported with random baselines")
    eval_seeds: list[int | None] = (
        list(args.eval_seeds) if args.eval_seeds is not None else [None]
    )
    with args.config.open("rb") as handle:
        full_config = tomllib.load(handle)
    config = full_config["experiment"]
    pos_config = full_config.get("position_ppo", {})
    max_size = pos_config.get("max_size", 50)
    accept_non_improving = pos_config.get("accept_non_improving", False)
    count = (
        config["test_instances_per_size"] if args.instances is None else args.instances
    )
    if count < 1:
        parser.error("--instances must be positive")
    model = None
    rl_methods = [m for m in args.methods if m in ("dqn", "ppo", "position_ppo")]
    if len(rl_methods) > 1:
        parser.error("Evaluate at most one RL method per invocation")
    if rl_methods:
        if args.model is None or args.training_seed is None:
            parser.error("--model and --training-seed are required for RL methods")
        import torch

        torch.set_num_threads(1)
        if rl_methods[0] == "dqn":
            from stable_baselines3 import DQN

            model = DQN.load(args.model, device="cpu")
        elif rl_methods[0] == "ppo":
            from stable_baselines3 import PPO

            model = PPO.load(args.model, device="cpu")
        else:
            from sb3_contrib import MaskablePPO

            model = MaskablePPO.load(args.model, device="cpu")
    output = args.output or Path(f"results/{args.split}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = ReferenceCache(args.reference_cache, config["reference_solution_limit"])
    pilot_rows = []
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for size in config["test_sizes"]:
            for index in range(count):
                coordinates = instance_coordinates(
                    size, index, config[f"{args.split}_seed"]
                )
                reference_length, _ = cache.get(coordinates)
                for method in args.methods:
                    for eval_seed in eval_seeds:
                        seed_tuple = (
                            (config[f"{args.split}_seed"], size, index, 9001)
                            if eval_seed is None
                            else (
                                config[f"{args.split}_seed"],
                                size,
                                index,
                                9001,
                                eval_seed,
                            )
                        )
                        rng = np.random.default_rng(np.random.SeedSequence(seed_tuple))
                        episode_rows = evaluate_episode(
                            coordinates,
                            method,
                            reference_length,
                            config["budget"],
                            rng,
                            model,
                            max_size=max_size,
                            accept_non_improving=accept_non_improving,
                        )
                        seed_column = (
                            args.training_seed
                            if method in ("dqn", "ppo", "position_ppo")
                            else (eval_seed if eval_seed is not None else "")
                        )
                        for row in episode_rows:
                            writer.writerow(
                                {
                                    "split": args.split,
                                    "size": size,
                                    "instance": index,
                                    "instance_key": coordinate_key(coordinates),
                                    "method": method,
                                    "training_seed": seed_column,
                                    **row,
                                }
                            )
                        if args.pilot_summary is not None:
                            optimum = first_local_optimum_iteration(
                                episode_rows, method
                            )
                            pilot_rows.append(
                                {
                                    "split": args.split,
                                    "size": size,
                                    "instance": index,
                                    "method": method,
                                    "first_local_optimum_iteration": optimum,
                                    "reached_within_budget": optimum is not None,
                                    "final_gap_percent": episode_rows[-1][
                                        "gap_percent"
                                    ],
                                }
                            )
    if args.pilot_summary is not None:
        args.pilot_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.pilot_summary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PILOT_FIELDS)
            writer.writeheader()
            writer.writerows(pilot_rows)


if __name__ == "__main__":
    main()
