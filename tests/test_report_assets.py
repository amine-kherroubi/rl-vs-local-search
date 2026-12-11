"""Check that report decisions use paired instance gaps."""

import pandas as pd
import pytest

from scripts.make_report_assets import build_assets


def test_paired_comparisons_and_incomplete_data(tmp_path):
    """Average agent seeds per instance before comparing with baselines."""
    rows = []
    gaps = {
        (0, "2opt", -1): 10.0,
        (1, "2opt", -1): 20.0,
        (0, "random", -1): 12.0,
        (1, "random", -1): 22.0,
        (0, "dqn", 1): 6.0,
        (0, "dqn", 2): 8.0,
        (1, "dqn", 1): 16.0,
        (1, "dqn", 2): 18.0,
    }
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
                    "length": 9.0 * (1.0 + gap / 100.0),
                    "reference_length": 9.0,
                    "gap_percent": gap,
                    "elapsed_seconds": 0.1,
                    "cumulative_evaluated_moves": iteration * 2,
                    "operator": "2opt",
                    "applied": False,
                }
            )
    input_path = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    training_dir = tmp_path / "models"
    training_dir.mkdir()
    for seed in (1, 2):
        pd.DataFrame([{"seed": seed, "training_seconds": seed * 10}]).to_csv(
            training_dir / f"dqn_seed_{seed}_summary.csv", index=False
        )
    config = {
        "budget": 2,
        "test_sizes": [4],
        "test_instances_per_size": 2,
        "training_seeds": [1, 2],
        "bootstrap_seed": 3,
        "bootstrap_samples": 100,
    }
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
    length_summary = pd.read_csv(output / "length_summary.csv")
    assert length_summary.loc[
        length_summary["method"] == "dqn", "mean_final_length"
    ].iloc[0] == pytest.approx(9.0 * 1.12)
    applied_summary = pd.read_csv(output / "operator_applied_summary.csv")
    assert (applied_summary["applied_choices"] == 0).all()
    assert (output / "length_by_iteration.png").exists()
    assert (output / "length_by_iteration_early.png").exists()
    with pytest.raises(ValueError, match="Incomplete DQN seed"):
        build_assets(
            [input_path], output, {**config, "training_seeds": [1, 2, 3]}, training_dir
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


def test_multi_seed_random_replaces_legacy_and_separates_position_suite(tmp_path):
    """5-seed random supersedes legacy single-seed random; position suite stays separate."""
    rows = []
    base = [
        (0, "2opt", -1, 10.0),
        (0, "random", -1, 99.0),
        (0, "random", 1, 11.0),
        (0, "random", 2, 13.0),
        (0, "dqn", 1, 7.0),
        (0, "dqn", 2, 9.0),
        (0, "ppo", 1, 8.0),
        (0, "ppo", 2, 10.0),
        (0, "position_random", 1, 20.0),
        (0, "position_random", 2, 22.0),
        (0, "position_ppo", 1, 12.0),
        (0, "position_ppo", 2, 14.0),
    ]
    for instance, method, seed, gap in base:
        for iteration in (1, 2):
            rows.append(
                {
                    "split": "test",
                    "size": 4,
                    "instance": instance,
                    "instance_key": f"inst-{instance}",
                    "method": method,
                    "training_seed": seed if seed >= 0 else "",
                    "iteration": iteration,
                    "starting_length": 10.0,
                    "length": 9.0 * (1.0 + gap / 100.0),
                    "reference_length": 9.0,
                    "gap_percent": gap,
                    "elapsed_seconds": 0.1,
                    "cumulative_evaluated_moves": iteration,
                    "operator": "2opt",
                    "applied": False,
                }
            )
    input_path = tmp_path / "all.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    training_dir = tmp_path / "models"
    training_dir.mkdir()
    for method in ("dqn", "ppo", "position_ppo"):
        for seed in (1, 2):
            pd.DataFrame(
                [
                    {
                        "seed": seed,
                        "selected_step": 1,
                        "best_validation_gap_percent": 1.0,
                        "training_seconds": seed * 10.0,
                        "validation_seconds": 1.0,
                    }
                ]
            ).to_csv(training_dir / f"{method}_seed_{seed}_summary.csv", index=False)
    config = {
        "budget": 2,
        "test_sizes": [4],
        "test_instances_per_size": 1,
        "training_seeds": [1, 2],
        "bootstrap_seed": 3,
        "bootstrap_samples": 100,
    }
    output = tmp_path / "assets"
    build_assets([input_path], output, config, training_dir)
    summary = pd.read_csv(output / "method_summary.csv")
    random_mean = summary.loc[summary["method"] == "random", "mean_gap_percent"].iloc[0]
    assert random_mean == pytest.approx(12.0)
    comparisons = pd.read_csv(output / "paired_comparisons.csv")
    assert comparisons.loc[comparisons["hypothesis"] == "H2", "mean_difference"].iloc[
        0
    ] == pytest.approx(-4.0)
    assert comparisons.loc[
        comparisons["hypothesis"] == "H2_ppo", "mean_difference"
    ].iloc[0] == pytest.approx(-3.0)
    pos_cmp = pd.read_csv(output / "position_paired_comparisons.csv")
    assert pos_cmp.loc[pos_cmp["hypothesis"] == "H_pos", "mean_difference"].iloc[
        0
    ] == pytest.approx(-8.0)
    assert (output / "position_gap_by_iteration.png").exists()
    assert (output / "position_length_by_iteration.png").exists()
    assert (output / "gap_vs_evaluations.png").exists()
