"""Check that report decisions use paired instance gaps."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.make_report_assets import (
    baseline_optima,
    build_assets,
    paired_comparisons,
)

CONFIG = {
    "budget": 2,
    "test_sizes": [4],
    "test_instances_per_size": 2,
    "training_seeds": [1, 2],
    "bootstrap_seed": 3,
    "bootstrap_samples": 100,
}
# Final gap of each (instance, method, training seed) episode; -1 marks a baseline.
GAPS = {
    (0, "2opt", -1): 10.0,
    (1, "2opt", -1): 20.0,
    (0, "random", -1): 12.0,
    (1, "random", -1): 22.0,
    (0, "dqn", 1): 6.0,
    (0, "dqn", 2): 8.0,
    (1, "dqn", 1): 16.0,
    (1, "dqn", 2): 18.0,
}


def result_rows(gaps: dict[tuple[int, str, int], float]) -> list[dict]:
    """Build complete two-step test episodes ending at the given gaps."""
    rows = []
    for (instance, method, seed), gap in gaps.items():
        for iteration in (1, 2):
            rows.append(
                {
                    "split": "test",
                    "size": 4,
                    "instance": instance,
                    "instance_key": f"instance-{instance}",
                    "method": method,
                    "training_seed": seed,
                    "iteration": iteration,
                    "starting_length": 10.0,
                    "reference_length": 9.0,
                    "gap_percent": gap,
                    "elapsed_seconds": 0.1,
                    "cumulative_evaluated_moves": iteration * 2,
                    "operator": "2opt",
                    "applied": False,
                }
            )
    return rows


def write_training_summaries(training_dir: Path) -> None:
    """Save the one-row training summary of each configured seed."""
    training_dir.mkdir()
    for seed in CONFIG["training_seeds"]:
        pd.DataFrame([{"seed": seed, "training_seconds": seed * 10}]).to_csv(
            training_dir / f"dqn_seed_{seed}_summary.csv", index=False
        )


def test_paired_comparisons_and_incomplete_data(tmp_path):
    """Average agent seeds per instance before comparing with baselines."""
    rows = result_rows(GAPS)
    input_path = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    config = CONFIG
    output = tmp_path / "assets"
    build_assets([input_path], output, config, training_dir)
    assert (output / "gap_by_iteration_early.png").exists()
    optimum = pd.read_csv(output / "baseline_optimum_summary.csv")
    assert optimum.loc[optimum["method"] == "2opt", "reached"].iloc[0] == 2
    comparisons = pd.read_csv(output / "paired_comparisons.csv")
    assert comparisons.loc[comparisons["hypothesis"] == "H1", "mean_difference"].iloc[
        0
    ] == pytest.approx(-3.0)
    assert comparisons.loc[comparisons["hypothesis"] == "H2", "mean_difference"].iloc[
        0
    ] == pytest.approx(-5.0)
    assert comparisons["supported"].all()
    resources = pd.read_csv(output / "resource_summary.csv")
    assert resources.loc[resources["method"] == "dqn", "mean_training_seconds"].iloc[
        0
    ] == pytest.approx(15.0)
    with pytest.raises(ValueError, match="Incomplete DQN seed"):
        build_assets(
            [input_path], output, {**config, "training_seeds": [1, 2, 3]}, training_dir
        )
    with pytest.raises(ValueError, match="unconfigured training seed"):
        build_assets(
            [input_path], output, {**config, "training_seeds": [1]}, training_dir
        )

    mismatched = pd.DataFrame(rows)
    mismatched.loc[
        (mismatched["instance"] == 0) & (mismatched["method"] == "dqn"),
        "instance_key",
    ] = "different-instance"
    mismatched_path = tmp_path / "mismatched.csv"
    mismatched.to_csv(mismatched_path, index=False)
    with pytest.raises(ValueError, match="Mismatched instance_key"):
        build_assets([mismatched_path], output, config, training_dir)

    incomplete = pd.DataFrame(rows).iloc[1:]
    incomplete_path = tmp_path / "incomplete.csv"
    incomplete.to_csv(incomplete_path, index=False)
    with pytest.raises(ValueError, match="Incomplete evaluation episode"):
        build_assets([incomplete_path], output, config, training_dir)


def test_optional_method_needs_every_instance(tmp_path):
    """VND is compared descriptively, so it must cover the same instances."""
    input_path = tmp_path / "test.csv"
    pd.DataFrame(result_rows({**GAPS, (0, "vnd", -1): 5.0})).to_csv(
        input_path, index=False
    )
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    with pytest.raises(ValueError, match="Incomplete vnd test set"):
        build_assets([input_path], tmp_path / "assets", CONFIG, training_dir)


def test_missing_value_behind_a_reported_median_is_rejected(tmp_path):
    """Pandas skips NaN in a median, so a blank timing must fail instead."""
    rows = pd.DataFrame(result_rows(GAPS))
    rows.loc[1, "elapsed_seconds"] = None  # Final step of the first episode.
    input_path = tmp_path / "test.csv"
    rows.to_csv(input_path, index=False)
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    with pytest.raises(ValueError, match="missing required values"):
        build_assets([input_path], tmp_path / "assets", CONFIG, training_dir)


def test_paired_comparisons_count_instances_where_dqn_is_worse():
    """The per-instance failure counts quoted in the report come from the data."""
    per_instance = pd.DataFrame(
        {
            "size": 4,
            "instance": [0, 0, 0, 1, 1, 1],
            "method": ["2opt", "random", "dqn"] * 2,
            "gap_percent": [1.0, 1.0, 2.0, 3.0, 1.0, 2.0],
        }
    )
    comparisons = paired_comparisons(per_instance, [4], np.random.default_rng(0), 10)
    worse = comparisons.set_index("hypothesis")["dqn_worse_instances"]
    assert worse.to_dict() == {"H1": 1, "H2": 2}


def test_baseline_optima_when_no_episode_reaches_one():
    """Episodes that never stall report no optimum step instead of crashing."""
    episodes = pd.DataFrame(
        {
            "size": 4,
            "instance": 0,
            "method": ["2opt", "2opt", "random", "random"],
            "iteration": [1, 2, 1, 2],
            "operator": ["2opt", "2opt", "swap", "relocate"],
            "applied": True,
        }
    )
    summary = baseline_optima(episodes)
    assert summary["instances"].tolist() == [1, 1]
    assert summary["reached"].tolist() == [0, 0]
    assert summary["median_step"].isna().all()
