"""Check DQN integration without starting a training run."""

import inspect
import tomllib
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO

from scripts.train import (
    ValidationCallback,
    build_agent,
    validation_cases,
    write_training_summary,
)
from tsp_rl.environment import TSPEnv
from tsp_rl.position_env import PositionTSPEnv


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
    assert "5,0," in summary.read_text()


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


def test_ppo_config_uses_episode_aligned_rollouts_and_gamma_one():
    """PPO keeps SB3 defaults except gamma=1 and rollout alignment with budget."""
    with Path("configs/experiment.toml").open("rb") as handle:
        full_config = tomllib.load(handle)
    ppo = full_config["ppo"]
    defaults = inspect.signature(PPO.__init__).parameters
    for name in (
        "learning_rate",
        "n_epochs",
        "gae_lambda",
        "clip_range",
        "vf_coef",
        "max_grad_norm",
    ):
        assert ppo[name] == defaults[name].default
    assert ppo["ent_coef"] == 0.01
    assert ppo["gamma"] == 1.0
    assert ppo["n_steps"] % full_config["experiment"]["budget"] == 0
    assert ppo["n_steps"] % ppo["batch_size"] == 0


def test_ppo_validation_runs_after_updates_and_tracks_validation_time(tmp_path):
    """PPO validates on rollout start (after train()) and on training end."""
    with Path("configs/experiment.toml").open("rb") as handle:
        config = tomllib.load(handle)
    config["ppo"]["n_steps"] = 4
    config["ppo"]["batch_size"] = 2
    config["ppo"]["n_epochs"] = 1
    env = TSPEnv(sizes=(4,), budget=2)
    model = build_agent("ppo", env, seed=7, config=config)
    cases = validation_cases(
        {"test_sizes": [4], "validation_instances_per_size": 1, "validation_seed": 5},
        CountingCache(),
    )
    callback = ValidationCallback(
        cases,
        budget=2,
        interval=4,
        model_path=tmp_path / "ppo_model",
        method="ppo",
    )
    model.learn(total_timesteps=8, callback=callback)
    assert [step for step, _ in callback.scores] == [4, 8]
    assert callback.validation_seconds > 0
    assert (tmp_path / "ppo_model.zip").exists()
    summary = tmp_path / "ppo_summary.csv"
    write_training_summary(
        summary, seed=7, callback=callback, elapsed=1.5, validation_seconds=0.2
    )
    lines = summary.read_text().strip().splitlines()
    assert lines[0].endswith(",validation_seconds")
    assert lines[1].endswith(",1.5,0.2")


def test_position_ppo_validation_save_and_load(tmp_path):
    """Maskable position PPO validates, saves, and reloads cleanly."""
    from sb3_contrib import MaskablePPO

    with Path("configs/experiment.toml").open("rb") as handle:
        config = tomllib.load(handle)
    config["position_ppo"]["n_steps"] = 4
    config["position_ppo"]["batch_size"] = 2
    config["position_ppo"]["n_epochs"] = 1
    env = PositionTSPEnv(sizes=(5,), max_size=6, budget=2)
    model = build_agent("position_ppo", env, seed=7, config=config)
    cases = validation_cases(
        {"test_sizes": [5], "validation_instances_per_size": 1, "validation_seed": 5},
        CountingCache(),
    )
    callback = ValidationCallback(
        cases,
        budget=2,
        interval=4,
        model_path=tmp_path / "position_model",
        method="position_ppo",
        max_size=6,
    )
    model.learn(total_timesteps=8, callback=callback)
    assert [step for step, _ in callback.scores] == [4, 8]
    loaded = MaskablePPO.load(tmp_path / "position_model.zip", device="cpu")
    obs, _ = env.reset(seed=7)
    action, _ = loaded.predict(obs, deterministic=True, action_masks=env.action_masks())
    assert env.action_masks()[int(action)]
