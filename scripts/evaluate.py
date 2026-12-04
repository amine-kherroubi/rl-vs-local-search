"""Evaluate policies on fixed, disjoint TSP instances."""

import argparse
import csv
import tomllib
from pathlib import Path

from tsp_rl.evaluation import (
    BASELINES,
    algorithm_class,
    env_options,
    episode_seed,
    evaluate_episode,
    first_local_optimum_iteration,
    make_policy,
    policy_rng,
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
    "kicks",
    "iteration",
    "starting_length",
    "length",
    "best_length",
    "reference_length",
    "gap_percent",
    "evaluated_moves",
    "cumulative_evaluated_moves",
    "elapsed_seconds",
    "operator",
    "applied",
    "kicked",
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


def main() -> None:
    """Write per-instance, per-iteration results to CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument(
        "--instances", type=int, help="Override count for a short pilot"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(BASELINES),
        help="Baselines, plus at most one agent from the config's [agents]",
    )
    parser.add_argument(
        "--kicks",
        action="store_true",
        help="Iterated local search: kick once a method's operators all fail",
    )
    parser.add_argument("--model", type=Path, help="Trained agent checkpoint")
    parser.add_argument("--training-seed", type=int, help="Seed of the trained agent")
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
        config = tomllib.load(handle)
    experiment = config["experiment"]
    # A config used only for baselines needs no agents.
    agents = config.get("agents", {})
    known = {*BASELINES, *agents}
    unknown = [method for method in args.methods if method not in known]
    if unknown:
        parser.error(f"unknown methods: {', '.join(unknown)}")
    trained = [method for method in args.methods if method in agents]
    if len(trained) > 1:
        parser.error("evaluate at most one agent per run")
    count = (
        experiment[f"{args.split}_instances_per_size"]
        if args.instances is None
        else args.instances
    )
    if count < 1:
        parser.error("--instances must be positive")
    model = None
    if trained:
        agent = agents[trained[0]]
        if args.model is None or args.training_seed is None:
            parser.error("--model and --training-seed are required for an agent")
        if agent["kicks"] != args.kicks:
            parser.error(f"{trained[0]} needs --kicks exactly when trained with them")
        # Imported here so that baseline-only runs never load PyTorch.
        import torch

        torch.set_num_threads(1)
        model = algorithm_class(agent["algorithm"]).load(args.model, device="cpu")
    split_seed = experiment[f"{args.split}_seed"]
    output = args.output or Path(f"results/{args.split}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = ReferenceCache(args.reference_cache, experiment["reference_solution_limit"])
    pilot_rows = []
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for size in experiment["test_sizes"]:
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
                    extended = method in agents and agents[method]["extended_state"]
                    options = env_options(
                        method, extended_state=extended, kicks=args.kicks
                    )
                    policy = make_policy(
                        method, policy_rng(split_seed, size, index), model
                    )
                    episode_rows = evaluate_episode(
                        coordinates,
                        policy,
                        reference_length,
                        experiment["budget"],
                        seed=episode_seed(split_seed, size, index),
                        **options,
                    )
                    training_seed = args.training_seed if method in agents else ""
                    writer.writerows(
                        {
                            **instance,
                            "method": method,
                            "training_seed": training_seed,
                            "kicks": args.kicks,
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
