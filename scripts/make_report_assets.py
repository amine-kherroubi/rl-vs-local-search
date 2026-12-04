"""Build result tables and figures from saved test CSVs without retraining."""

import argparse
import tomllib
import zlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from tsp_rl.evaluation import (
    BASELINES,
    POSITION_BASELINES,
    first_local_optimum_iteration,
    wasted_actions,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Baselines every report compares agents with; VND and random moves are extras.
REQUIRED_BASELINES = ("2opt", "random")
# H1 and H2 are the declared hypotheses; the other comparisons are descriptive.
COMPARISONS = (
    ("2opt", "H1"),
    ("random", "H2"),
    ("vnd", "VND"),
    ("random_move", "random move"),
)
REQUIRED_COLUMNS = [
    "size",
    "instance",
    "instance_key",
    "method",
    "kicks",
    "iteration",
    "starting_length",
    "reference_length",
    "gap_percent",
    "cumulative_evaluated_moves",
    "elapsed_seconds",
    "operator",
    "applied",
    "kicked",
]
EPISODE_KEY = ["size", "instance", "method", "training_seed"]
# What the local-optimum and wasted-action rules read from each step.
STEP_COLUMNS = ["iteration", "operator", "applied", "kicked"]
# Most improvement happens early, so a second figure zooms in on it.
EARLY_ITERATIONS = 50


def cell_rng(seed: int, *keys: object) -> np.random.Generator:
    """Seed one table cell's bootstrap from the cell, not from the cells before.

    Adding an agent or VND to a report then leaves every other interval as is.
    CRC-32 turns the keys into stable integers, unlike Python's salted hash.
    """
    return np.random.default_rng(
        [seed, *(zlib.crc32(str(key).encode()) for key in keys)]
    )


def confidence_interval(
    values: np.ndarray, rng: np.random.Generator, samples: int
) -> tuple[float, float]:
    """Return a percentile bootstrap 95% interval for the mean."""
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, (2.5, 97.5))
    return float(low), float(high)


def load_test_results(inputs: list[Path], budget: int) -> pd.DataFrame:
    """Read evaluation CSVs and reject incomplete or inconsistent test episodes."""
    data = pd.concat([pd.read_csv(path) for path in inputs], ignore_index=True)
    data = data.loc[data["split"] == "test"].copy()
    if data.empty:
        raise ValueError("No test results found")
    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Test results contain missing required values")
    if data["kicks"].nunique() != 1:
        raise ValueError("Results mix runs with and without kicks")
    # Baselines have no training seed, and groupby drops rows with a missing key.
    data["training_seed"] = data["training_seed"].fillna(-1).astype(int)
    if data.duplicated([*EPISODE_KEY, "iteration"]).any():
        raise ValueError("Duplicate evaluation rows")
    for column in ("instance_key", "starting_length", "reference_length"):
        if data.groupby(["size", "instance"])[column].nunique().gt(1).any():
            raise ValueError(f"Mismatched {column} for a test instance")
    if (data.groupby(EPISODE_KEY)["iteration"].nunique() != budget).any():
        raise ValueError("Incomplete evaluation episode")
    if data["iteration"].min() != 1 or data["iteration"].max() != budget:
        raise ValueError("Iteration values exceed the configured budget")
    return data


def setting_agents(agents: dict[str, dict], kicks: bool) -> list[str]:
    """Return, in config order, the agents trained with or without kicks."""
    return [name for name, agent in agents.items() if agent["kicks"] == kicks]


def position_methods(agents: dict[str, dict]) -> set[str]:
    """Return the methods that choose a single move per iteration."""
    choosers = [name for name, agent in agents.items() if agent["positions"]]
    return {*POSITION_BASELINES, *choosers}


def check_coverage(final: pd.DataFrame, config: dict, agents: list[str]) -> list[str]:
    """Require each size, method and agent seed on every test instance.

    Returns the agents present in the results, in config order.
    """
    if set(final["size"]) != set(config["test_sizes"]):
        raise ValueError("Test sizes differ from the configured sizes")
    methods = set(final["method"])
    unknown = methods - set(BASELINES) - set(POSITION_BASELINES) - set(agents)
    if unknown:
        raise ValueError(f"Results include an unconfigured method: {sorted(unknown)}")
    present = [agent for agent in agents if agent in methods]
    if not present:
        raise ValueError("Results include no agent trained for this setting")
    expected = set(range(config["test_instances_per_size"]))
    for size in config["test_sizes"]:
        rows = final.loc[final["size"] == size]
        # An optional method summarized on fewer instances would not be comparable.
        for method in sorted(methods | set(REQUIRED_BASELINES)):
            if set(rows.loc[rows["method"] == method, "instance"]) != expected:
                raise ValueError(f"Incomplete {method} test set at size {size}")
        for agent in present:
            runs = rows.loc[rows["method"] == agent]
            for seed in config["training_seeds"]:
                if set(runs.loc[runs["training_seed"] == seed, "instance"]) != expected:
                    raise ValueError(f"Incomplete {agent} seed {seed} at size {size}")
            if set(runs["training_seed"]) != set(config["training_seeds"]):
                raise ValueError(f"{agent} has an unconfigured training seed")
    return present


def summarize_methods(
    per_instance: pd.DataFrame, seed: int, samples: int
) -> pd.DataFrame:
    """Average final gaps per size and method, with a bootstrap interval."""
    summaries = []
    for (size, method), group in per_instance.groupby(["size", "method"]):
        values = group["gap_percent"].to_numpy()
        rng = cell_rng(seed, "method", size, method)
        low, high = confidence_interval(values, rng, samples)
        summaries.append(
            {
                "size": size,
                "method": method,
                "instances": len(values),
                "mean_gap_percent": values.mean(),
                "ci_low": low,
                "ci_high": high,
                "median_episode_seconds": group["elapsed_seconds"].median(),
                "mean_evaluated_moves": group["evaluated_moves"].mean(),
            }
        )
    return pd.DataFrame(summaries)


def load_training_summaries(
    training_dir: Path, agents: list[str], seeds: list[int]
) -> pd.DataFrame:
    """Read the one-row training summary saved for each agent and seed."""
    summaries = []
    for agent in agents:
        for seed in seeds:
            path = training_dir / f"{agent}_seed_{seed}_summary.csv"
            if not path.exists():
                raise ValueError(f"Missing training-time record: {path}")
            summary = pd.read_csv(path)
            if len(summary) != 1 or int(summary["seed"].iloc[0]) != seed:
                raise ValueError(f"Invalid training summary: {path}")
            summary.insert(0, "agent", agent)
            summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)


def summarize_resources(
    method_summary: pd.DataFrame, training: pd.DataFrame
) -> pd.DataFrame:
    """Pair each method's inference cost with its mean training time."""
    resources = method_summary[
        ["size", "method", "median_episode_seconds", "mean_evaluated_moves"]
    ].copy()
    seconds = training.groupby("agent")["training_seconds"].mean()
    resources["mean_training_seconds"] = np.where(
        resources["method"].isin([*BASELINES, *POSITION_BASELINES]),
        0.0,
        resources["method"].map(seconds),
    )
    return resources


def paired_comparisons(
    per_instance: pd.DataFrame,
    sizes: list[int],
    agents: list[str],
    seed: int,
    samples: int,
) -> pd.DataFrame:
    """Bootstrap the per-instance gap difference between each agent and baseline."""
    comparisons = []
    for size in sizes:
        wide = per_instance.loc[per_instance["size"] == size].pivot(
            index="instance", columns="method", values="gap_percent"
        )
        for agent in agents:
            for baseline, label in COMPARISONS:
                # VND is optional, so its comparison appears only when it ran.
                if baseline not in wide.columns:
                    continue
                differences = (wide[agent] - wide[baseline]).to_numpy()
                rng = cell_rng(seed, "paired", size, agent, baseline)
                low, high = confidence_interval(differences, rng, samples)
                comparisons.append(
                    {
                        "size": size,
                        "agent": agent,
                        "comparison": label,
                        "instances": len(differences),
                        "mean_difference": differences.mean(),
                        "ci_low": low,
                        "ci_high": high,
                        "supported": high < 0,
                        "agent_worse_instances": int((differences > 0).sum()),
                    }
                )
    return pd.DataFrame(comparisons)


def baseline_optima(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize when baseline episodes first reached a local optimum."""
    rows = []
    baselines = data.loc[data["method"].isin(BASELINES)]
    for (size, instance, method), group in baselines.groupby(
        ["size", "instance", "method"]
    ):
        episode = group.sort_values("iteration")[STEP_COLUMNS].to_dict("records")
        rows.append(
            {
                "size": size,
                "instance": instance,
                "method": method,
                "first_local_optimum_iteration": first_local_optimum_iteration(
                    episode, method
                ),
            }
        )
    optima = pd.DataFrame(rows)
    # If no episode reached an optimum the column holds only None, which pandas
    # stores as objects and cannot take the median of.
    optima["first_local_optimum_iteration"] = pd.to_numeric(
        optima["first_local_optimum_iteration"]
    )
    return optima.groupby(["size", "method"], as_index=False).agg(
        instances=("instance", "count"),
        reached=("first_local_optimum_iteration", "count"),
        median_step=("first_local_optimum_iteration", "median"),
        latest_step=("first_local_optimum_iteration", "max"),
    )


def wasted_action_summary(data: pd.DataFrame, skipped: set[str]) -> pd.DataFrame:
    """Summarize wasted steps and proved local optima for each method and size.

    ``skipped`` methods choose single moves: a failed move proves no local
    optimum, and their action mask already forbids rerunning it.
    """
    rows = []
    for (size, _, method, _), group in data.groupby(EPISODE_KEY):
        if method in skipped:
            continue
        episode = group.sort_values("iteration")[STEP_COLUMNS].to_dict("records")
        wasted, avoidable = wasted_actions(episode, method)
        reached = first_local_optimum_iteration(episode, method) is not None
        rows.append(
            {
                "size": size,
                "method": method,
                "wasted_percent": 100 * wasted / len(episode),
                "avoidable_wasted_percent": 100 * avoidable / len(episode),
                "local_optimum": reached,
            }
        )
    episodes = pd.DataFrame(rows)
    # Each agent seed counts as its own episode: this describes how a policy acts.
    return episodes.groupby(["size", "method"], as_index=False).agg(
        episodes=("local_optimum", "size"),
        wasted_percent=("wasted_percent", "mean"),
        avoidable_wasted_percent=("avoidable_wasted_percent", "mean"),
        local_optimum_episodes=("local_optimum", "sum"),
    )


def plot_gap_curves(
    data: pd.DataFrame, sizes: list[int], budget: int, output_dir: Path
) -> None:
    """Plot mean gap against iteration, in full and zoomed on early iterations."""
    curves = data.groupby(["size", "method", "iteration"], as_index=False)[
        "gap_percent"
    ].mean()
    figure, axes = plt.subplots(1, len(sizes), figsize=(15, 4))
    axes = np.atleast_1d(axes)
    for axis, size in zip(axes, sizes, strict=True):
        for method, group in curves.loc[curves["size"] == size].groupby("method"):
            axis.plot(group["iteration"], group["gap_percent"], label=method)
        axis.set(title=f"{size} cities", xlabel="Iteration", ylabel="Mean gap (%)")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "gap_by_iteration.png", dpi=150)
    for axis in axes:
        axis.set_xlim(0, min(EARLY_ITERATIONS, budget))
    figure.savefig(output_dir / "gap_by_iteration_early.png", dpi=150)
    plt.close(figure)


def plot_gap_distribution(
    per_instance: pd.DataFrame, sizes: list[int], output_dir: Path
) -> None:
    """Box-plot the final gaps of each method at each size."""
    figure, axes = plt.subplots(1, len(sizes), figsize=(15, 4))
    for axis, size in zip(np.atleast_1d(axes), sizes, strict=True):
        part = per_instance.loc[per_instance["size"] == size]
        methods = sorted(part["method"].unique())
        axis.boxplot(
            [part.loc[part["method"] == method, "gap_percent"] for method in methods],
            tick_labels=methods,
        )
        axis.set(title=f"{size} cities", ylabel="Final gap (%)")
    figure.tight_layout()
    figure.savefig(output_dir / "gap_distribution.png", dpi=150)
    plt.close(figure)


def plot_operator_choices(
    data: pd.DataFrame, agents: list[str], output_dir: Path
) -> None:
    """Plot, per agent, the share of choices going to each operator by iteration."""
    figure, axes = plt.subplots(
        len(agents), 1, figsize=(8, 3 * len(agents)), squeeze=False
    )
    for axis, agent in zip(axes[:, 0], agents, strict=True):
        choices = data.loc[data["method"] == agent]
        frequencies = (
            choices.groupby(["iteration", "operator"]).size().unstack(fill_value=0)
        )
        frequencies = frequencies.div(frequencies.sum(axis=1), axis=0)
        frequencies.plot.area(ax=axis)
        axis.set(title=agent, xlabel="Iteration", ylabel="Share of choices")
    figure.tight_layout()
    figure.savefig(output_dir / "operator_choices.png", dpi=150)
    plt.close(figure)


def build_assets(
    inputs: list[Path],
    output_dir: Path,
    config: dict,
    agents: dict[str, dict],
    training_dir: Path,
) -> None:
    """Summarize saved test episodes of one setting and draw the figures."""
    data = load_test_results(inputs, config["budget"])
    kicks = bool(data["kicks"].iloc[0])
    final = data.loc[data["iteration"] == config["budget"]]
    present = check_coverage(final, config, setting_agents(agents, kicks))
    training = load_training_summaries(training_dir, present, config["training_seeds"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Averaging an agent over training seeds makes each instance count once.
    per_instance = final.groupby(["size", "instance", "method"], as_index=False).agg(
        gap_percent=("gap_percent", "mean"),
        elapsed_seconds=("elapsed_seconds", "mean"),
        evaluated_moves=("cumulative_evaluated_moves", "mean"),
    )
    seed, samples = config["bootstrap_seed"], config["bootstrap_samples"]
    method_summary = summarize_methods(per_instance, seed, samples)
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    training.to_csv(output_dir / "agent_training_summary.csv", index=False)
    summarize_resources(method_summary, training).to_csv(
        output_dir / "resource_summary.csv", index=False
    )
    seed_summary = (
        final.loc[final["method"].isin(present)]
        .groupby(["size", "method", "training_seed"], as_index=False)["gap_percent"]
        .mean()
    )
    seed_summary.to_csv(output_dir / "agent_seed_summary.csv", index=False)
    comparisons = paired_comparisons(
        per_instance, sorted(config["test_sizes"]), present, seed, samples
    )
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    baseline_optima(data).to_csv(
        output_dir / "baseline_optimum_summary.csv", index=False
    )
    wasted_action_summary(data, position_methods(agents)).to_csv(
        output_dir / "wasted_action_summary.csv", index=False
    )

    plot_gap_curves(data, config["test_sizes"], config["budget"], output_dir)
    plot_gap_distribution(per_instance, config["test_sizes"], output_dir)
    plot_operator_choices(data, present, output_dir)


def main() -> None:
    """Read saved evaluation CSVs and write report assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/report_assets")
    )
    parser.add_argument("--training-dir", type=Path, default=Path("results/models"))
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    build_assets(
        args.inputs,
        args.output_dir,
        config["experiment"],
        config["agents"],
        args.training_dir,
    )


if __name__ == "__main__":
    main()
