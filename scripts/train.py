"""Train one DQN seed and select its best validation checkpoint."""

import argparse
import csv
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from tsp_rl.environment import TSPEnv
from tsp_rl.evaluation import ModelPolicy, evaluate_episode
from tsp_rl.instances import instance_coordinates
from tsp_rl.reference import ReferenceCache


class ValidationCallback(BaseCallback):
    """Save a checkpoint whenever mean validation gap improves."""

    def __init__(
        self,
        cases: list[tuple[np.ndarray, float]],
        budget: int,
        interval: int,
        model_path: Path,
    ) -> None:
        super().__init__()
        self.cases = cases
        self.budget = budget
        self.interval = interval
        self.model_path = model_path
        self.best_gap = float("inf")
        self.best_step = 0
        self.scores: list[tuple[int, float]] = []

    def validate(self) -> float:
        """Evaluate on fixed validation instances, never on test instances."""
        policy = ModelPolicy(self.model)
        gaps = []
        for coordinates, reference_length in self.cases:
            rows = evaluate_episode(coordinates, policy, reference_length, self.budget)
            gaps.append(rows[-1]["gap_percent"])
        mean_gap = float(np.mean(gaps))
        self.scores.append((self.num_timesteps, mean_gap))
        if mean_gap < self.best_gap:
            self.best_gap = mean_gap
            self.best_step = self.num_timesteps
            self.model.save(self.model_path)
        return mean_gap

    def _on_step(self) -> bool:
        if self.num_timesteps % self.interval == 0:
            self.validate()
        return True


def validation_cases(
    config: dict, cache: ReferenceCache
) -> list[tuple[np.ndarray, float]]:
    """Prepare fixed validation instances and references before timing training."""
    cases = []
    for size in config["test_sizes"]:
        for index in range(config["validation_instances_per_size"]):
            coordinates = instance_coordinates(size, index, config["validation_seed"])
            reference_length, _ = cache.get(coordinates)
            cases.append((coordinates, reference_length))
    return cases


def write_validation_scores(path: Path, scores: list[tuple[int, float]]) -> None:
    """Save the mean validation gap at every checked step as a local log."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "mean_gap_percent"))
        writer.writerows(scores)


def write_training_summary(
    path: Path, seed: int, callback: ValidationCallback, elapsed: float
) -> None:
    """Save the selected checkpoint and timing as a small result CSV."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("seed", "selected_step", "best_validation_gap_percent", "training_seconds")
        )
        writer.writerow((seed, callback.best_step, callback.best_gap, elapsed))


def main() -> None:
    """Train one configured seed and write validation scores and elapsed time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/models"))
    parser.add_argument(
        "--reference-cache", type=Path, default=Path("results/references.csv")
    )
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    experiment, dqn = config["experiment"], config["dqn"]
    if args.seed not in experiment["training_seeds"]:
        parser.error("--seed must be listed in training_seeds")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cache = ReferenceCache(args.reference_cache, experiment["reference_solution_limit"])
    cases = validation_cases(experiment, cache)
    start = time.perf_counter()
    env = TSPEnv(
        tuple(range(experiment["train_min_size"], experiment["train_max_size"] + 1)),
        experiment["budget"],
    )
    model = DQN(
        "MlpPolicy",
        env,
        seed=args.seed,
        device="cpu",
        verbose=0,
        gamma=dqn["gamma"],
        learning_rate=dqn["learning_rate"],
        buffer_size=dqn["buffer_size"],
        learning_starts=dqn["learning_starts"],
        batch_size=dqn["batch_size"],
        target_update_interval=dqn["target_update_interval"],
        exploration_fraction=dqn["exploration_fraction"],
        exploration_final_eps=dqn["exploration_final_eps"],
    )
    callback = ValidationCallback(
        cases,
        experiment["budget"],
        dqn["validation_every_steps"],
        args.output_dir / f"dqn_seed_{args.seed}",
    )
    model.learn(total_timesteps=dqn["training_steps"], callback=callback)
    if not callback.scores or callback.scores[-1][0] != model.num_timesteps:
        callback.validate()
    elapsed = time.perf_counter() - start
    write_validation_scores(
        args.output_dir / f"dqn_seed_{args.seed}_validation.csv", callback.scores
    )
    write_training_summary(
        args.output_dir / f"dqn_seed_{args.seed}_summary.csv",
        args.seed,
        callback,
        elapsed,
    )


if __name__ == "__main__":
    main()
