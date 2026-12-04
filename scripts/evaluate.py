"""Evaluate policies on fixed, disjoint TSP instances."""

import argparse
import csv
import tomllib
from pathlib import Path

import numpy as np

from tsp_rl.evaluation import (
    BASELINES,
    METHODS,
    evaluate_episode,
    first_local_optimum_iteration,
    make_policy,
)
from tsp_rl.instances import instance_coordinates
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
# Appended to an instance's seed so the random policy never reuses its stream.
POLICY_STREAM = 9001


def policy_rng(split_seed: int, size: int, index: int) -> np.random.Generator:
    """Seed the random policy per instance, independently of method order."""
    return np.random.default_rng(
        np.random.SeedSequence((split_seed, size, index, POLICY_STREAM))
    )


def main() -> None:
    """Write per-instance, per-iteration results to CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument(
        "--instances", type=int, help="Override count for a short pilot"
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=BASELINES)
    parser.add_argument("--model", type=Path, help="DQN checkpoint, when using dqn")
    parser.add_argument("--training-seed", type=int, help="Seed used for the DQN model")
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
            method not in BASELINES for method in args.methods
        ):
            parser.error("--pilot-summary requires validation baseline methods")
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)["experiment"]
    count = (
        config[f"{args.split}_instances_per_size"]
        if args.instances is None
        else args.instances
    )
    if count < 1:
        parser.error("--instances must be positive")
    model = None
    if "dqn" in args.methods:
        if args.model is None or args.training_seed is None:
            parser.error("--model and --training-seed are required for dqn")
        # Imported here so that baseline-only runs never load PyTorch.
        import torch
        from stable_baselines3 import DQN

        torch.set_num_threads(1)
        model = DQN.load(args.model, device="cpu")
    split_seed = config[f"{args.split}_seed"]
    output = args.output or Path(f"results/{args.split}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = ReferenceCache(args.reference_cache, config["reference_solution_limit"])
    pilot_rows = []
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for size in config["test_sizes"]:
            for index in range(count):
                coordinates = instance_coordinates(size, index, split_seed)
                reference_length, _ = cache.get(coordinates)
                instance = {
                    "split": args.split,
                    "size": size,
                    "instance": index,
                    "instance_key": coordinate_key(coordinates),
                }
                for method in args.methods:
                    policy = make_policy(
                        method, policy_rng(split_seed, size, index), model
                    )
                    episode_rows = evaluate_episode(
                        coordinates, policy, reference_length, config["budget"]
                    )
                    training_seed = args.training_seed if method == "dqn" else ""
                    writer.writerows(
                        {
                            **instance,
                            "method": method,
                            "training_seed": training_seed,
                            **row,
                        }
                        for row in episode_rows
                    )
                    if args.pilot_summary is not None:
                        optimum = first_local_optimum_iteration(episode_rows, method)
                        pilot_rows.append(
                            {
                                "split": args.split,
                                "size": size,
                                "instance": index,
                                "method": method,
                                "first_local_optimum_iteration": optimum,
                                "reached_within_budget": optimum is not None,
                                "final_gap_percent": episode_rows[-1]["gap_percent"],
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
