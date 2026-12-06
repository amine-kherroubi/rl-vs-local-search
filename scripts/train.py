"""Train one RL seed (DQN or PPO) and select its best validation checkpoint."""

import argparse
import csv
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from scripts.evaluate import evaluate_episode, instance_coordinates
from tsp_rl.environment import TSPEnv
from tsp_rl.position_env import PositionTSPEnv
from tsp_rl.position_policy import PairwisePositionPolicy
from tsp_rl.reference import ReferenceCache


class ValidationCallback(BaseCallback):
    """Save a checkpoint whenever mean validation gap improves."""

    def __init__(
        self,
        cases: list[tuple[np.ndarray, float]],
        budget: int,
        interval: int,
        model_path: Path,
        method: str = "dqn",
        max_size: int = 50,
        accept_non_improving: bool = False,
    ):
        super().__init__()
        self.cases = cases
        self.budget = budget
        self.interval = interval
        self.model_path = model_path
        self.method = method
        self.max_size = max_size
        self.accept_non_improving = accept_non_improving
        self.best_gap = float("inf")
        self.best_step = 0
        self.scores: list[tuple[int, float]] = []
        self.validation_seconds = 0.0
        self._next_validation_step = interval

    def validate(self) -> float:
        """Evaluate on fixed validation instances, never on test instances."""
        start = time.perf_counter()
        gaps = []
        for coordinates, reference_length in self.cases:
            rows = evaluate_episode(
                coordinates,
                self.method,
                reference_length,
                self.budget,
                np.random.default_rng(0),
                self.model,
                max_size=self.max_size,
                accept_non_improving=self.accept_non_improving,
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

    def _on_rollout_start(self) -> None:
        """For on-policy algorithms, validate right after the preceding train() update."""
        if (
            self.method in ("ppo", "position_ppo")
            and self.num_timesteps >= self._next_validation_step
        ):
            self.validate()
            while self._next_validation_step <= self.num_timesteps:
                self._next_validation_step += self.interval

    def _on_step(self) -> bool:
        if self.method == "dqn" and self.num_timesteps % self.interval == 0:
            self.validate()
        return True

    def _on_training_end(self) -> None:
        if not self.scores or self.scores[-1][0] != self.num_timesteps:
            self.validate()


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


def write_training_summary(
    path: Path,
    seed: int,
    callback: ValidationCallback,
    elapsed: float,
    validation_seconds: float = 0.0,
) -> None:
    """Save the selected checkpoint and pure training/validation times to CSV."""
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
            (seed, callback.best_step, callback.best_gap, elapsed, validation_seconds)
        )


def build_agent(agent: str, env, seed: int, config: dict):
    """Instantiate DQN, PPO, or Masked position PPO from the experiment config."""
    if agent == "dqn":
        dqn = config["dqn"]
        return DQN(
            "MlpPolicy",
            env,
            seed=seed,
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
    if agent == "ppo":
        ppo = config["ppo"]
        return PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            verbose=0,
            gamma=ppo["gamma"],
            learning_rate=ppo["learning_rate"],
            n_steps=ppo["n_steps"],
            batch_size=ppo["batch_size"],
            n_epochs=ppo["n_epochs"],
            gae_lambda=ppo["gae_lambda"],
            clip_range=ppo["clip_range"],
            ent_coef=ppo["ent_coef"],
            vf_coef=ppo["vf_coef"],
            max_grad_norm=ppo["max_grad_norm"],
        )
    if agent == "position_ppo":
        pos = config["position_ppo"]
        masked_env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
        return MaskablePPO(
            PairwisePositionPolicy,
            masked_env,
            seed=seed,
            device="cpu",
            verbose=0,
            gamma=pos["gamma"],
            learning_rate=pos["learning_rate"],
            n_steps=pos["n_steps"],
            batch_size=pos["batch_size"],
            n_epochs=pos["n_epochs"],
            gae_lambda=pos["gae_lambda"],
            clip_range=pos["clip_range"],
            ent_coef=pos["ent_coef"],
            vf_coef=pos["vf_coef"],
            max_grad_norm=pos["max_grad_norm"],
        )
    raise ValueError(f"Unknown agent: {agent}")


def main() -> None:
    """Train one configured seed and write validation scores and elapsed time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument(
        "--agent", choices=("dqn", "ppo", "position_ppo"), default="dqn"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/models"))
    parser.add_argument(
        "--reference-cache", type=Path, default=Path("results/references.csv")
    )
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    experiment, agent_config = config["experiment"], config[args.agent]
    if args.seed not in experiment["training_seeds"]:
        parser.error("--seed must be listed in training_seeds")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cache = ReferenceCache(args.reference_cache, experiment["reference_solution_limit"])
    cases = validation_cases(experiment, cache)
    start = time.perf_counter()
    train_sizes = tuple(
        range(experiment["train_min_size"], experiment["train_max_size"] + 1)
    )
    if args.agent == "position_ppo":
        max_size = agent_config["max_size"]
        accept_non_improving = agent_config["accept_non_improving"]
        env = PositionTSPEnv(
            train_sizes,
            max_size=max_size,
            budget=experiment["budget"],
            accept_non_improving=accept_non_improving,
        )
    else:
        max_size = 50
        accept_non_improving = False
        env = TSPEnv(train_sizes, experiment["budget"])
    model = build_agent(args.agent, env, args.seed, config)
    callback = ValidationCallback(
        cases,
        experiment["budget"],
        agent_config["validation_every_steps"],
        args.output_dir / f"{args.agent}_seed_{args.seed}",
        method=args.agent,
        max_size=max_size,
        accept_non_improving=accept_non_improving,
    )
    model.learn(total_timesteps=agent_config["training_steps"], callback=callback)
    total_elapsed = time.perf_counter() - start
    pure_training = max(0.0, total_elapsed - callback.validation_seconds)
    with (args.output_dir / f"{args.agent}_seed_{args.seed}_validation.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "mean_gap_percent"))
        for step, gap in callback.scores:
            writer.writerow((step, gap))
    write_training_summary(
        args.output_dir / f"{args.agent}_seed_{args.seed}_summary.csv",
        args.seed,
        callback,
        pure_training,
        callback.validation_seconds,
    )


if __name__ == "__main__":
    main()
