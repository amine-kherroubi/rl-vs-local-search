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
AGENTS = {
    "dqn": {
        "algorithm": "dqn",
        "extended_state": False,
        "kicks": False,
        "positions": False,
    },
    "dqn_kicks": {
        "algorithm": "dqn",
        "extended_state": True,
        "kicks": True,
        "positions": False,
    },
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


def result_rows(
    gaps: dict[tuple[int, str, int], float], kicks: bool = False
) -> list[dict]:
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
                    "kicks": kicks,
                    "iteration": iteration,
                    "starting_length": 10.0,
                    "reference_length": 9.0,
                    "gap_percent": gap,
                    "elapsed_seconds": 0.1,
                    "cumulative_evaluated_moves": iteration * 2,
                    "operator": "2opt",
                    "applied": False,
                    "kicked": False,
                }
            )
    return rows


def write_training_summaries(training_dir: Path, agent: str = "dqn") -> None:
    """Save the one-row training summary of each configured seed."""
    training_dir.mkdir(exist_ok=True)
    for seed in CONFIG["training_seeds"]:
        pd.DataFrame([{"seed": seed, "training_seconds": seed * 10}]).to_csv(
            training_dir / f"{agent}_seed_{seed}_summary.csv", index=False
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
    build_assets([input_path], output, config, AGENTS, training_dir)
    assert (output / "gap_by_iteration_early.png").exists()
    optimum = pd.read_csv(output / "baseline_optimum_summary.csv")
    assert optimum.loc[optimum["method"] == "2opt", "reached"].iloc[0] == 2
    # Every fixture episode fails 2-opt twice: the second step is wasted, and it is
    # avoidable only for methods that could still try relocate or swap.
    wasted = pd.read_csv(output / "wasted_action_summary.csv").set_index("method")
    assert wasted["episodes"].to_dict() == {"2opt": 2, "dqn": 4, "random": 2}
    assert wasted["wasted_percent"].eq(50.0).all()
    assert wasted["avoidable_wasted_percent"].to_dict() == {
        "2opt": 0.0,
        "dqn": 50.0,
        "random": 50.0,
    }
    assert wasted["local_optimum_episodes"].to_dict() == {
        "2opt": 2,
        "dqn": 0,
        "random": 0,
    }
    comparisons = pd.read_csv(output / "paired_comparisons.csv")
    assert set(comparisons["agent"]) == {"dqn"}
    assert comparisons.loc[comparisons["comparison"] == "H1", "mean_difference"].iloc[
        0
    ] == pytest.approx(-3.0)
    assert comparisons.loc[comparisons["comparison"] == "H2", "mean_difference"].iloc[
        0
    ] == pytest.approx(-5.0)
    assert comparisons["supported"].all()
    resources = pd.read_csv(output / "resource_summary.csv")
    assert resources.loc[resources["method"] == "dqn", "mean_training_seconds"].iloc[
        0
    ] == pytest.approx(15.0)
    with pytest.raises(ValueError, match="Incomplete dqn seed"):
        build_assets(
            [input_path],
            output,
            {**config, "training_seeds": [1, 2, 3]},
            AGENTS,
            training_dir,
        )
    with pytest.raises(ValueError, match="unconfigured training seed"):
        build_assets(
            [input_path],
            output,
            {**config, "training_seeds": [1]},
            AGENTS,
            training_dir,
        )

    mismatched = pd.DataFrame(rows)
    mismatched.loc[
        (mismatched["instance"] == 0) & (mismatched["method"] == "dqn"),
        "instance_key",
    ] = "different-instance"
    mismatched_path = tmp_path / "mismatched.csv"
    mismatched.to_csv(mismatched_path, index=False)
    with pytest.raises(ValueError, match="Mismatched instance_key"):
        build_assets([mismatched_path], output, config, AGENTS, training_dir)

    incomplete = pd.DataFrame(rows).iloc[1:]
    incomplete_path = tmp_path / "incomplete.csv"
    incomplete.to_csv(incomplete_path, index=False)
    with pytest.raises(ValueError, match="Incomplete evaluation episode"):
        build_assets([incomplete_path], output, config, AGENTS, training_dir)


def test_report_covers_one_kick_setting_at_a_time(tmp_path):
    """Kick runs are compared only with kick runs, by their own agents."""
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    plain = tmp_path / "plain.csv"
    pd.DataFrame(result_rows(GAPS)).to_csv(plain, index=False)
    kicked = tmp_path / "kicked.csv"
    pd.DataFrame(result_rows({(0, "2opt", -1): 1.0}, kicks=True)).to_csv(
        kicked, index=False
    )
    with pytest.raises(ValueError, match="mix runs"):
        build_assets([plain, kicked], tmp_path / "assets", CONFIG, AGENTS, training_dir)
    # The plain-setting dqn agent is not configured for the kick setting.
    relabelled = tmp_path / "relabelled.csv"
    pd.DataFrame(result_rows(GAPS, kicks=True)).to_csv(relabelled, index=False)
    with pytest.raises(ValueError, match="unconfigured method"):
        build_assets([relabelled], tmp_path / "assets", CONFIG, AGENTS, training_dir)


def test_single_move_methods_stay_out_of_local_optimum_tables(tmp_path):
    """A failed single move proves no local optimum, so those tables skip it."""
    agents = {
        **AGENTS,
        "ppo_positions": {
            "algorithm": "maskable_ppo",
            "extended_state": False,
            "kicks": False,
            "positions": True,
        },
    }
    gaps = {**GAPS, (0, "random_move", -1): 15.0, (1, "random_move", -1): 25.0}
    input_path = tmp_path / "test.csv"
    pd.DataFrame(result_rows(gaps)).to_csv(input_path, index=False)
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    output = tmp_path / "assets"
    build_assets([input_path], output, CONFIG, agents, training_dir)
    wasted = pd.read_csv(output / "wasted_action_summary.csv")
    assert set(wasted["method"]) == {"2opt", "dqn", "random"}
    optima = pd.read_csv(output / "baseline_optimum_summary.csv")
    assert set(optima["method"]) == {"2opt", "random"}
    comparisons = pd.read_csv(output / "paired_comparisons.csv")
    by_label = comparisons.set_index("comparison")["mean_difference"]
    # The dqn gaps average 7 and 17 over seeds, against 15 and 25.
    assert by_label["random move"] == pytest.approx(-8.0)
    resources = pd.read_csv(output / "resource_summary.csv").set_index("method")
    assert resources.loc["random_move", "mean_training_seconds"] == 0.0


def test_optional_method_needs_every_instance(tmp_path):
    """VND is compared descriptively, so it must cover the same instances."""
    input_path = tmp_path / "test.csv"
    pd.DataFrame(result_rows({**GAPS, (0, "vnd", -1): 5.0})).to_csv(
        input_path, index=False
    )
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    with pytest.raises(ValueError, match="Incomplete vnd test set"):
        build_assets([input_path], tmp_path / "assets", CONFIG, AGENTS, training_dir)


def test_missing_value_behind_a_reported_median_is_rejected(tmp_path):
    """Pandas skips NaN in a median, so a blank timing must fail instead."""
    rows = pd.DataFrame(result_rows(GAPS))
    rows.loc[1, "elapsed_seconds"] = None  # Final step of the first episode.
    input_path = tmp_path / "test.csv"
    rows.to_csv(input_path, index=False)
    training_dir = tmp_path / "models"
    write_training_summaries(training_dir)
    with pytest.raises(ValueError, match="missing required values"):
        build_assets([input_path], tmp_path / "assets", CONFIG, AGENTS, training_dir)


def test_paired_comparisons_count_instances_where_the_agent_is_worse():
    """The per-instance failure counts quoted in the report come from the data."""
    per_instance = pd.DataFrame(
        {
            "size": 4,
            "instance": [0, 0, 0, 1, 1, 1],
            "method": ["2opt", "random", "dqn"] * 2,
            "gap_percent": [1.0, 1.0, 2.0, 3.0, 1.0, 2.0],
        }
    )
    comparisons = paired_comparisons(per_instance, [4], ["dqn"], 0, 10)
    worse = comparisons.set_index("comparison")["agent_worse_instances"]
    assert worse.to_dict() == {"H1": 1, "H2": 2}


def test_adding_an_agent_or_vnd_leaves_other_intervals_unchanged():
    """Each interval has its own bootstrap stream, so extensions shift nothing."""
    methods = ["2opt", "random", "dqn", "vnd", "ppo"]
    gaps = np.random.default_rng(0).random((5, len(methods)))
    per_instance = pd.DataFrame(
        [
            {"size": 4, "instance": instance, "method": method, "gap_percent": gap}
            for instance, row in enumerate(gaps)
            for method, gap in zip(methods, row, strict=True)
        ]
    )
    core = per_instance.loc[per_instance["method"].isin(methods[:3])]
    alone = paired_comparisons(core, [4], ["dqn"], 7, 200).set_index("comparison")
    together = paired_comparisons(per_instance, [4], ["dqn", "ppo"], 7, 200)
    assert set(together["comparison"]) == {"H1", "H2", "VND"}
    dqn = together.loc[together["agent"] == "dqn"].set_index("comparison")
    for column in ("ci_low", "ci_high"):
        assert (
            dqn.loc[["H1", "H2"], column].tolist()
            == alone.loc[["H1", "H2"], column].tolist()
        )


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
            "kicked": False,
        }
    )
    summary = baseline_optima(episodes)
    assert summary["instances"].tolist() == [1, 1]
    assert summary["reached"].tolist() == [0, 0]
    assert summary["median_step"].isna().all()
