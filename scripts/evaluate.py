"""Evaluate policies on fixed, disjoint TSP instances."""

import argparse
import csv
import tomllib
from pathlib import Path

from tsp_rl.evaluation import (
    BASELINES,
    MASKED_ALGORITHMS,
    POSITION_BASELINES,
    algorithm_class,
    episode_seed,
    evaluate_episode,
    first_local_optimum_iteration,
    make_policy,
    method_env_options,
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
        help="Baselines, plus at most one agent from the config's [agents]; "
        "by default, every baseline of the setting",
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
    # Single-move baselines have no kick setting.
    methods = args.methods or [*BASELINES, *([] if args.kicks else POSITION_BASELINES)]
    baselines = {*BASELINES, *POSITION_BASELINES}
    if args.pilot_summary is not None:
        if args.split != "validation" or any(
            method not in baselines for method in methods
        ):
            parser.error("--pilot-summary requires validation baseline methods")
    if args.kicks and any(method in POSITION_BASELINES for method in methods):
        parser.error("single-move baselines do not run with --kicks")
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    experiment = config["experiment"]
    # A config used only for baselines needs no agents.
    agents = config.get("agents", {})
    known = {*baselines, *agents}
    unknown = [method for method in methods if method not in known]
    if unknown:
        parser.error(f"unknown methods: {', '.join(unknown)}")
    trained = [method for method in methods if method in agents]
    if len(trained) > 1:
        parser.error("evaluate at most one agent per run")
    count = (
        experiment[f"{args.split}_instances_per_size"]
        if args.instances is None
        else args.instances
    )
    if count < 1:
        parser.error("--instances must be positive")
    model, masked = None, False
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
        masked = agent["algorithm"] in MASKED_ALGORITHMS
    # Each method runs in the environment and state it was built or trained for.
    method_options = {
        method: method_env_options(
            method, agents, kicks=args.kicks, max_size=experiment["train_max_size"]
        )
        for method in methods
    }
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
                for method in methods:
                    policy = make_policy(
                        method,
                        policy_rng(split_seed, size, index),
                        model,
                        masked=masked,
                    )
                    episode_rows = evaluate_episode(
                        coordinates,
                        policy,
                        reference_length,
                        experiment["budget"],
                        seed=episode_seed(split_seed, size, index),
                        **method_options[method],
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
                    # A failed single move does not prove a local optimum.
                    if args.pilot_summary is not None and method in BASELINES:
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
