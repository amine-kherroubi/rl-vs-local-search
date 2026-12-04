"""Check DQN integration without starting a training run."""

import inspect
import tomllib
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

from scripts.train import ValidationCallback, validation_cases, write_training_summary
from tsp_rl.environment import TSPEnv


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
