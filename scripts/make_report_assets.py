"""Build result tables and figures from saved test CSVs without retraining."""

import argparse
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from tsp_rl.evaluation import BASELINES, first_local_optimum_iteration

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# DQN and the baselines its hypotheses compare against; VND is an optional extra.
REQUIRED_METHODS = ("2opt", "random", "dqn")
HYPOTHESES = (("2opt", "H1"), ("random", "H2"))
REQUIRED_COLUMNS = [
    "size",
    "instance",
    "instance_key",
    "method",
    "iteration",
    "starting_length",
    "reference_length",
    "gap_percent",
    "cumulative_evaluated_moves",
    "elapsed_seconds",
    "operator",
    "applied",
]
EPISODE_KEY = ["size", "instance", "method", "training_seed"]
# Most improvement happens early, so a second figure zooms in on it.
EARLY_ITERATIONS = 50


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


def check_coverage(final: pd.DataFrame, config: dict) -> None:
    """Require each size, method and DQN seed on every test instance."""
    if set(final["size"]) != set(config["test_sizes"]):
        raise ValueError("Test sizes differ from the configured sizes")
    expected = set(range(config["test_instances_per_size"]))
    # An optional method summarized on fewer instances would not be comparable.
    methods = sorted(set(REQUIRED_METHODS) | set(final["method"]))
    for size in config["test_sizes"]:
        rows = final.loc[final["size"] == size]
        for method in methods:
            if set(rows.loc[rows["method"] == method, "instance"]) != expected:
                raise ValueError(f"Incomplete {method} test set at size {size}")
        dqn = rows.loc[rows["method"] == "dqn"]
        for seed in config["training_seeds"]:
            if set(dqn.loc[dqn["training_seed"] == seed, "instance"]) != expected:
                raise ValueError(f"Incomplete DQN seed {seed} at size {size}")
    seeds = set(final.loc[final["method"] == "dqn", "training_seed"])
    if seeds != set(config["training_seeds"]):
        raise ValueError("DQN results include an unconfigured training seed")


def summarize_methods(
    per_instance: pd.DataFrame, rng: np.random.Generator, samples: int
) -> pd.DataFrame:
    """Average final gaps per size and method, with a bootstrap interval."""
    summaries = []
    for (size, method), group in per_instance.groupby(["size", "method"]):
        values = group["gap_percent"].to_numpy()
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


def load_training_summaries(training_dir: Path, seeds: list[int]) -> pd.DataFrame:
    """Read the one-row training summary saved for each configured seed."""
    summaries = []
    for seed in seeds:
        path = training_dir / f"dqn_seed_{seed}_summary.csv"
        if not path.exists():
            raise ValueError(f"Missing training-time record: {path}")
        summary = pd.read_csv(path)
        if len(summary) != 1 or int(summary["seed"].iloc[0]) != seed:
            raise ValueError(f"Invalid training summary: {path}")
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)


def summarize_resources(
    method_summary: pd.DataFrame, training: pd.DataFrame
) -> pd.DataFrame:
    """Pair each method's inference cost with DQN's mean training time."""
    resources = method_summary[
        ["size", "method", "median_episode_seconds", "mean_evaluated_moves"]
    ].copy()
    training_seconds = training["training_seconds"].to_numpy().mean()
    resources["mean_training_seconds"] = np.where(
        resources["method"] == "dqn", training_seconds, 0.0
    )
    return resources


def paired_comparisons(
    per_instance: pd.DataFrame,
    sizes: list[int],
    rng: np.random.Generator,
    samples: int,
) -> pd.DataFrame:
    """Bootstrap the per-instance gap difference between DQN and each baseline."""
    comparisons = []
    for size in sizes:
        wide = per_instance.loc[per_instance["size"] == size].pivot(
            index="instance", columns="method", values="gap_percent"
        )
        for baseline, hypothesis in HYPOTHESES:
            differences = (wide["dqn"] - wide[baseline]).to_numpy()
            low, high = confidence_interval(differences, rng, samples)
            comparisons.append(
                {
                    "size": size,
                    "hypothesis": hypothesis,
                    "instances": len(differences),
                    "mean_difference": differences.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "supported": high < 0,
                    "dqn_worse_instances": int((differences > 0).sum()),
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
        episode = group.sort_values("iteration")[
            ["iteration", "operator", "applied"]
        ].to_dict("records")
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


def plot_operator_choices(data: pd.DataFrame, output_dir: Path) -> None:
    """Plot the share of DQN choices going to each operator at each iteration."""
    choices = data.loc[data["method"] == "dqn"]
    frequencies = (
        choices.groupby(["iteration", "operator"]).size().unstack(fill_value=0)
    )
    frequencies = frequencies.div(frequencies.sum(axis=1), axis=0)
    axis = frequencies.plot.area(figsize=(8, 4))
    axis.set(xlabel="Iteration", ylabel="Fraction of DQN choices")
    axis.figure.tight_layout()
    axis.figure.savefig(output_dir / "operator_choices.png", dpi=150)
    plt.close(axis.figure)


def build_assets(
    inputs: list[Path], output_dir: Path, config: dict, training_dir: Path
) -> None:
    """Summarize saved test episodes and draw the planned comparison figures."""
    data = load_test_results(inputs, config["budget"])
    final = data.loc[data["iteration"] == config["budget"]]
    check_coverage(final, config)
    training = load_training_summaries(training_dir, config["training_seeds"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Averaging DQN over training seeds makes each instance count once.
    per_instance = final.groupby(["size", "instance", "method"], as_index=False).agg(
        gap_percent=("gap_percent", "mean"),
        elapsed_seconds=("elapsed_seconds", "mean"),
        evaluated_moves=("cumulative_evaluated_moves", "mean"),
    )
    # One generator, drawn from in a fixed order, keeps every interval repeatable.
    rng = np.random.default_rng(config["bootstrap_seed"])
    samples = config["bootstrap_samples"]
    method_summary = summarize_methods(per_instance, rng, samples)
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    training.to_csv(output_dir / "dqn_training_summary.csv", index=False)
    summarize_resources(method_summary, training).to_csv(
        output_dir / "resource_summary.csv", index=False
    )
    seed_summary = (
        final.loc[final["method"] == "dqn"]
        .groupby(["size", "training_seed"], as_index=False)["gap_percent"]
        .mean()
    )
    seed_summary.to_csv(output_dir / "dqn_seed_summary.csv", index=False)
    comparisons = paired_comparisons(
        per_instance, sorted(config["test_sizes"]), rng, samples
    )
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    baseline_optima(data).to_csv(
        output_dir / "baseline_optimum_summary.csv", index=False
    )

    plot_gap_curves(data, config["test_sizes"], config["budget"], output_dir)
    plot_gap_distribution(per_instance, config["test_sizes"], output_dir)
    plot_operator_choices(data, output_dir)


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
        config = tomllib.load(handle)["experiment"]
    build_assets(args.inputs, args.output_dir, config, args.training_dir)


if __name__ == "__main__":
    main()
