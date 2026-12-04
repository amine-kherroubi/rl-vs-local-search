"""Check agent integration without starting a full training run."""

import csv
import inspect
import tomllib
from pathlib import Path

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN, PPO

from scripts.train import (
    TRAINING_KEYS,
    ValidationCallback,
    build_model,
    validation_cases,
    write_training_summary,
)
from tsp_rl.environment import TSPEnv, make_env
from tsp_rl.evaluation import MASKED_ALGORITHMS, ModelPolicy, method_env_options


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


def test_position_agent_trains_and_validates_with_action_masks(tmp_path):
    """MaskablePPO acts only through the masks, in training and in validation.

    The environment rejects any move that is not on the instance, so a masking
    gap anywhere would stop this short run with an error.
    """
    config = {
        "test_sizes": [6],
        "validation_instances_per_size": 1,
        "validation_seed": 5,
    }
    cases = validation_cases(config, CountingCache())
    env = make_env((6, 7), 4, positions=8)
    model = MaskablePPO(
        "MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, seed=0, device="cpu"
    )
    callback = ValidationCallback(
        cases,
        budget=4,
        interval=8,
        model_path=tmp_path / "model",
        episode_options={"positions": 8},
        masked=True,
    )
    model.learn(total_timesteps=16, callback=callback)
    assert [step for step, _ in callback.scores] == [8, 16]
    assert (tmp_path / "model.zip").exists()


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


@pytest.mark.parametrize(
    ("section", "algorithm"), [("ppo", PPO), ("maskable_ppo", MaskablePPO)]
)
def test_ppo_configs_use_library_defaults_except_discount(section, algorithm):
    """PPO agents start, like DQN, from the pinned library defaults with gamma one."""
    with Path("configs/experiment.toml").open("rb") as handle:
        config = tomllib.load(handle)[section]
    defaults = inspect.signature(algorithm.__init__).parameters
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
        "positions": False,
    }
    for name, agent in config["agents"].items():
        masked = agent["algorithm"] in MASKED_ALGORITHMS
        # Only masks keep a position-choice policy on the instance's moves.
        assert masked or not agent["positions"]
        options = method_env_options(
            name,
            config["agents"],
            kicks=agent["kicks"],
            max_size=config["experiment"]["train_max_size"],
        )
        env = make_env((20,), 3, **options)
        model = build_model(agent["algorithm"], config[agent["algorithm"]], env, 0)
        observation, _ = env.reset(seed=0)
        action = ModelPolicy(model, masked=masked).choose(
            observation, env.action_masks()
        )
        assert env.action_masks()[action]
        env.step(action)
