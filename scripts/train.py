"""Train one agent seed and select its best validation checkpoint."""

import argparse
import csv
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

from tsp_rl.environment import TSPEnv, make_env
from tsp_rl.evaluation import (
    MASKED_ALGORITHMS,
    ModelPolicy,
    algorithm_class,
    episode_seed,
    evaluate_episode,
    method_env_options,
)
from tsp_rl.instances import instance_coordinates
from tsp_rl.reference import ReferenceCache

# Config keys that drive the training loop rather than the algorithm.
TRAINING_KEYS = ("training_steps", "validation_every_steps")


class ValidationCallback(BaseCallback):
    """Save a checkpoint whenever mean validation gap improves.

    The time spent validating is recorded, so that it can be reported apart
    from the time spent learning.
    """

    def __init__(
        self,
        cases: list[tuple[np.ndarray, float, int]],
        budget: int,
        interval: int,
        model_path: Path,
        episode_options: dict[str, Any] | None = None,
        *,
        masked: bool = False,
    ) -> None:
        super().__init__()
        self.cases = cases
        self.budget = budget
        self.interval = interval
        self.model_path = model_path
        # Validation must use the state, kicks and action masks of training.
        self.episode_options = {} if episode_options is None else episode_options
        self.masked = masked
        self.best_gap = float("inf")
        self.best_step = 0
        self.scores: list[tuple[int, float]] = []
        self.validation_seconds = 0.0

    def validate(self) -> float:
        """Evaluate on fixed validation instances, never on test instances."""
        start = time.perf_counter()
        policy = ModelPolicy(self.model, masked=self.masked)
        gaps = []
        for coordinates, reference_length, seed in self.cases:
            rows = evaluate_episode(
                coordinates,
                policy,
                reference_length,
                self.budget,
                seed=seed,
                **self.episode_options,
            )
            gaps.append(rows[-1]["gap_percent"])
        mean_gap = float(np.mean(gaps))
        self.scores.append((self.num_timesteps, mean_gap))
        if mean_gap < self.best_gap:
            self.best_gap = mean_gap
            self.best_step = self.num_timesteps
            self.model.save(self.model_path)
        self.validation_seconds += time.perf_counter() - start
        return mean_gap

    def _on_step(self) -> bool:
        if self.num_timesteps % self.interval == 0:
            self.validate()
        return True


def validation_cases(
    config: dict, cache: ReferenceCache
) -> list[tuple[np.ndarray, float, int]]:
    """Prepare validation instances, references and kick seeds before timing."""
    cases = []
    for size in config["test_sizes"]:
        for index in range(config["validation_instances_per_size"]):
            coordinates = instance_coordinates(size, index, config["validation_seed"])
            reference_length, _ = cache.get(coordinates)
            seed = episode_seed(config["validation_seed"], size, index)
            cases.append((coordinates, reference_length, seed))
    return cases


def build_model(
    algorithm: str, hyperparameters: dict[str, Any], env: TSPEnv, seed: int
) -> BaseAlgorithm:
    """Create an untrained model from its configured settings, on the CPU."""
    settings = {
        key: value for key, value in hyperparameters.items() if key not in TRAINING_KEYS
    }
    return algorithm_class(algorithm)(
        "MlpPolicy", env, seed=seed, device="cpu", verbose=0, **settings
    )


def write_validation_scores(path: Path, scores: list[tuple[int, float]]) -> None:
    """Save the mean validation gap at every checked step as a local log."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "mean_gap_percent"))
        writer.writerows(scores)


def write_training_summary(
    path: Path, seed: int, callback: ValidationCallback, elapsed: float
) -> None:
    """Save the selected checkpoint and timing as a small result CSV.

    ``elapsed`` covers the whole timed run; training time excludes the
    checkpoint validations inside it, which are reported in their own column.
    """
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "seed",
                "selected_step",
                "best_validation_gap_percent",
                "training_seconds",
                "validation_seconds",
            )
        )
        writer.writerow(
            (
                seed,
                callback.best_step,
                callback.best_gap,
                elapsed - callback.validation_seconds,
                callback.validation_seconds,
            )
        )


def main() -> None:
    """Train one configured agent seed and write validation scores and time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--agent", default="dqn", help="Name from the [agents] table")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/models"))
    parser.add_argument(
        "--reference-cache", type=Path, default=Path("results/references.csv")
    )
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    experiment, agents = config["experiment"], config["agents"]
    if args.agent not in agents:
        parser.error("--agent must be listed in the [agents] table")
    if args.seed not in experiment["training_seeds"]:
        parser.error("--seed must be listed in training_seeds")
    agent = agents[args.agent]
    masked = agent["algorithm"] in MASKED_ALGORITHMS
    if agent["positions"] and not masked:
        parser.error("a position-choice agent needs an algorithm with action masks")
    hyperparameters = config[agent["algorithm"]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cache = ReferenceCache(args.reference_cache, experiment["reference_solution_limit"])
    cases = validation_cases(experiment, cache)
    options = method_env_options(
        args.agent,
        agents,
        kicks=agent["kicks"],
        max_size=experiment["train_max_size"],
    )
    start = time.perf_counter()
    env = make_env(
        tuple(range(experiment["train_min_size"], experiment["train_max_size"] + 1)),
        experiment["budget"],
        **options,
    )
    model = build_model(agent["algorithm"], hyperparameters, env, args.seed)
    name = f"{args.agent}_seed_{args.seed}"
    callback = ValidationCallback(
        cases,
        experiment["budget"],
        hyperparameters["validation_every_steps"],
        args.output_dir / name,
        episode_options=options,
        masked=masked,
    )
    model.learn(total_timesteps=hyperparameters["training_steps"], callback=callback)
    if not callback.scores or callback.scores[-1][0] != model.num_timesteps:
        callback.validate()
    elapsed = time.perf_counter() - start
    write_validation_scores(
        args.output_dir / f"{name}_validation.csv", callback.scores
    )
    write_training_summary(
        args.output_dir / f"{name}_summary.csv", args.seed, callback, elapsed
    )


if __name__ == "__main__":
    main()
