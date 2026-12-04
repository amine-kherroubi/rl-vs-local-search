"""Build result tables and figures from saved test CSVs without retraining."""

import argparse
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from scripts.evaluate import first_local_optimum_iteration

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def confidence_interval(values: np.ndarray, rng: np.random.Generator, samples: int):
    """Return a percentile bootstrap interval for the mean."""
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(np.percentile(means, (2.5, 97.5)))


def build_assets(
    inputs: list[Path], output_dir: Path, config: dict, training_dir: Path
) -> None:
    """Summarize saved test episodes and draw the planned comparison figures."""
    frames = [pd.read_csv(path) for path in inputs]
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[data["split"] == "test"].copy()
    if data.empty:
        raise ValueError("No test results found")
    required = [
        "size",
        "instance",
        "instance_key",
        "method",
        "iteration",
        "starting_length",
        "reference_length",
        "gap_percent",
    ]
    if data[required].isna().any().any():
        raise ValueError("Test results contain missing required values")
    data["training_seed"] = data["training_seed"].fillna(-1).astype(int)
    episode_key = ["size", "instance", "method", "training_seed"]
    row_key = [*episode_key, "iteration"]
    if data.duplicated(row_key).any():
        raise ValueError("Duplicate evaluation rows")
    for column in ("instance_key", "starting_length", "reference_length"):
        if data.groupby(["size", "instance"])[column].nunique().gt(1).any():
            raise ValueError(f"Mismatched {column} for a test instance")
    if (data.groupby(episode_key)["iteration"].nunique() != config["budget"]).any():
        raise ValueError("Incomplete evaluation episode")
    if data["iteration"].min() != 1 or data["iteration"].max() != config["budget"]:
        raise ValueError("Iteration values exceed the configured budget")
    final = data.loc[data["iteration"] == config["budget"]].copy()
    if final.empty:
        raise ValueError("No complete test episodes found")
    expected_instances = set(range(config["test_instances_per_size"]))
    for size in config["test_sizes"]:
        size_rows = final.loc[final["size"] == size]
        for method in ("2opt", "random", "dqn"):
            method_rows = size_rows.loc[size_rows["method"] == method]
            if set(method_rows["instance"]) != expected_instances:
                raise ValueError(f"Incomplete {method} test set at size {size}")
        for seed in config["training_seeds"]:
            seed_rows = size_rows.loc[
                (size_rows["method"] == "dqn") & (size_rows["training_seed"] == seed)
            ]
            if set(seed_rows["instance"]) != expected_instances:
                raise ValueError(f"Incomplete DQN seed {seed} at size {size}")
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["bootstrap_seed"])

    per_instance = final.groupby(["size", "instance", "method"], as_index=False).agg(
        gap_percent=("gap_percent", "mean"),
        elapsed_seconds=("elapsed_seconds", "mean"),
        evaluated_moves=("cumulative_evaluated_moves", "mean"),
    )
    summaries = []
    for (size, method), group in per_instance.groupby(["size", "method"]):
        values = group["gap_percent"].to_numpy()
        low, high = confidence_interval(values, rng, config["bootstrap_samples"])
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
    pd.DataFrame(summaries).to_csv(output_dir / "method_summary.csv", index=False)

    training_times = {}
    training_summaries = []
    for seed in config["training_seeds"]:
        path = training_dir / f"dqn_seed_{seed}_summary.csv"
        if not path.exists():
            raise ValueError(f"Missing training-time record: {path}")
        summary = pd.read_csv(path)
        if len(summary) != 1 or int(summary["seed"].iloc[0]) != seed:
            raise ValueError(f"Invalid training summary: {path}")
        training_times[seed] = float(summary["training_seconds"].iloc[0])
        training_summaries.append(summary)
    pd.concat(training_summaries, ignore_index=True).to_csv(
        output_dir / "dqn_training_summary.csv", index=False
    )
    resources = pd.DataFrame(summaries)[
        ["size", "method", "median_episode_seconds", "mean_evaluated_moves"]
    ].copy()
    resources["mean_training_seconds"] = resources["method"].map(
        {"dqn": np.mean(list(training_times.values()))}
    )
    resources.loc[resources["method"] != "dqn", "mean_training_seconds"] = 0.0
    resources.to_csv(output_dir / "resource_summary.csv", index=False)

    seed_summary = (
        final.loc[final["method"] == "dqn"]
        .groupby(["size", "training_seed"], as_index=False)["gap_percent"]
        .mean()
    )
    seed_summary.to_csv(output_dir / "dqn_seed_summary.csv", index=False)

    comparisons = []
    for size in sorted(final["size"].unique()):
        part = per_instance.loc[per_instance["size"] == size]
        wide = part.pivot(index="instance", columns="method", values="gap_percent")
        if "dqn" not in wide:
            continue
        for baseline, hypothesis in (("2opt", "H1"), ("random", "H2")):
            if baseline not in wide:
                continue
            paired = wide[["dqn", baseline]].dropna()
            differences = (paired["dqn"] - paired[baseline]).to_numpy()
            low, high = confidence_interval(
                differences, rng, config["bootstrap_samples"]
            )
            comparisons.append(
                {
                    "size": size,
                    "hypothesis": hypothesis,
                    "instances": len(differences),
                    "mean_difference": differences.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "supported": high < 0,
                }
            )
    pd.DataFrame(comparisons).to_csv(output_dir / "paired_comparisons.csv", index=False)

    optimum_rows = []
    baseline_data = data.loc[data["method"].isin(("2opt", "random", "vnd"))]
    for (size, instance, method), group in baseline_data.groupby(
        ["size", "instance", "method"]
    ):
        episode = group.sort_values("iteration")[
            ["iteration", "operator", "applied"]
        ].to_dict("records")
        optimum_rows.append(
            {
                "size": size,
                "instance": instance,
                "method": method,
                "first_local_optimum_iteration": first_local_optimum_iteration(
                    episode, method
                ),
            }
        )
    optima = pd.DataFrame(optimum_rows)
    optimum_summary = optima.groupby(["size", "method"], as_index=False).agg(
        instances=("instance", "count"),
        reached=("first_local_optimum_iteration", "count"),
        median_step=("first_local_optimum_iteration", "median"),
        latest_step=("first_local_optimum_iteration", "max"),
    )
    optimum_summary.to_csv(output_dir / "baseline_optimum_summary.csv", index=False)

    curves = data.groupby(["size", "method", "iteration"], as_index=False)[
        "gap_percent"
    ].mean()
    figure, axes = plt.subplots(1, len(config["test_sizes"]), figsize=(15, 4))
    for axis, size in zip(np.atleast_1d(axes), config["test_sizes"], strict=True):
        for method, group in curves.loc[curves["size"] == size].groupby("method"):
            axis.plot(group["iteration"], group["gap_percent"], label=method)
        axis.set(title=f"{size} cities", xlabel="Iteration", ylabel="Mean gap (%)")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "gap_by_iteration.png", dpi=150)
    for axis in np.atleast_1d(axes):
        axis.set_xlim(0, min(50, config["budget"]))
    figure.savefig(output_dir / "gap_by_iteration_early.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(config["test_sizes"]), figsize=(15, 4))
    for axis, size in zip(np.atleast_1d(axes), config["test_sizes"], strict=True):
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

    choices = data.loc[data["method"] == "dqn"]
    if not choices.empty:
        frequencies = (
            choices.groupby(["iteration", "operator"]).size().unstack(fill_value=0)
        )
        frequencies = frequencies.div(frequencies.sum(axis=1), axis=0)
        axis = frequencies.plot.area(figsize=(8, 4))
        axis.set(xlabel="Iteration", ylabel="Fraction of DQN choices")
        axis.figure.tight_layout()
        axis.figure.savefig(output_dir / "operator_choices.png", dpi=150)
        plt.close(axis.figure)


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
