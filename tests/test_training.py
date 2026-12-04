"""Check agent integration without starting a training run."""

import csv
import inspect
import tomllib
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import DQN, PPO

from scripts.train import (
    TRAINING_KEYS,
    ValidationCallback,
    build_model,
    validation_cases,
    write_training_summary,
)
from tsp_rl.environment import TSPEnv
from tsp_rl.evaluation import env_options


class CountingCache:
    """Count reference lookups while preparing validation instances."""

    def __init__(self):
        self.calls = 0

    def get(self, coordinates):
        """Return a positive reference length for the test case."""
        self.calls += 1
        return 1.0, list(range(len(coordinates)))


def test_validation_references_are_prepared_once(tmp_path):
    """Model validation does not solve references inside the training timer."""
    config = {
        "test_sizes": [4],
        "validation_instances_per_size": 2,
        "validation_seed": 5,
    }
    cache = CountingCache()
    cases = validation_cases(config, cache)
    assert cache.calls == 2
    model = DQN("MlpPolicy", TSPEnv(sizes=(4,), budget=2), seed=5, device="cpu")
    observation = model.get_env().reset()
    action, _ = model.predict(observation, deterministic=True)
    assert int(action[0]) in range(3)
    callback = ValidationCallback(
        cases, budget=2, interval=1, model_path=tmp_path / "model"
    )
    callback.init_callback(model)
    assert np.isfinite(callback.validate())
    assert cache.calls == 2
    assert (tmp_path / "model.zip").exists()
    summary = tmp_path / "summary.csv"
    write_training_summary(summary, seed=5, callback=callback, elapsed=1.25)
    with summary.open(newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert (row["seed"], row["selected_step"]) == ("5", "0")
    # Validation time is reported apart from, not inside, training time.
    assert float(row["validation_seconds"]) == callback.validation_seconds > 0
    assert float(row["training_seconds"]) == pytest.approx(
        1.25 - callback.validation_seconds
    )


def test_replay_buffer_stores_the_budget_end_as_terminal():
    """DQN must not bootstrap past the last step, whose state says no time is left.

    Pardo et al. show that a time-aware agent's TD target at a time-limit end is
    the reward alone; a stored timeout would make DQN bootstrap there instead.
    """
    budget = 3
    model = DQN(
        "MlpPolicy",
        TSPEnv(sizes=(5,), budget=budget),
        seed=0,
        device="cpu",
        buffer_size=100,
    )
    model.learn(total_timesteps=2 * budget)
    buffer = model.replay_buffer
    stored = buffer.pos
    assert stored >= 2 * budget
    last_steps = np.arange(stored) % budget == budget - 1
    np.testing.assert_array_equal(buffer.dones[:stored, 0], last_steps)
    assert not buffer.timeouts[:stored].any()
    assert (buffer.next_observations[:stored, 0, -1][last_steps] == 0).all()


def test_dqn_config_uses_library_defaults_except_discount():
    """Keep the first DQN run on the planned SB3 defaults with gamma one."""
    with Path("configs/experiment.toml").open("rb") as handle:
        config = tomllib.load(handle)["dqn"]
    defaults = inspect.signature(DQN.__init__).parameters
    for name in (
        "learning_rate",
        "buffer_size",
        "learning_starts",
        "batch_size",
        "target_update_interval",
        "exploration_fraction",
        "exploration_final_eps",
    ):
        assert config[name] == defaults[name].default
    assert config["gamma"] == 1.0


def test_ppo_config_uses_library_defaults_except_discount():
    """PPO starts, like DQN, from the pinned SB3 defaults with gamma one."""
    with Path("configs/experiment.toml").open("rb") as handle:
        config = tomllib.load(handle)["ppo"]
    defaults = inspect.signature(PPO.__init__).parameters
    for name, value in config.items():
        if name not in (*TRAINING_KEYS, "gamma"):
            assert value == defaults[name].default, name
    assert config["gamma"] == 1.0


def test_every_configured_agent_builds_and_acts():
    """Each agent's algorithm, settings and state fit its own environment."""
    with Path("configs/experiment.toml").open("rb") as handle:
        config = tomllib.load(handle)
    # H1 and H2 rest on the specified agent with the specified state.
    assert config["agents"]["dqn"] == {
        "algorithm": "dqn",
        "extended_state": False,
        "kicks": False,
    }
    for name, agent in config["agents"].items():
        options = env_options(
            name, extended_state=agent["extended_state"], kicks=agent["kicks"]
        )
        env = TSPEnv(sizes=(20,), budget=3, **options)
        model = build_model(agent["algorithm"], config[agent["algorithm"]], env, 0)
        observation, _ = env.reset(seed=0)
        action, _ = model.predict(observation, deterministic=True)
        assert env.action_space.contains(int(action))
