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

OPERATOR_METHODS = ("2opt", "random", "vnd", "dqn", "ppo")
POSITION_METHODS = ("position_random", "position_ppo")
RL_METHODS = ("dqn", "ppo", "position_ppo")


def confidence_interval(values: np.ndarray, rng: np.random.Generator, samples: int):
    """Return a percentile bootstrap interval for the mean."""
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(np.percentile(means, (2.5, 97.5)))


def _deduplicate_random_baselines(data: pd.DataFrame) -> pd.DataFrame:
    """Prefer multi-seed random runs over legacy single-seed rows when both exist."""
    for method in ("random", "position_random"):
        mask = data["method"] == method
        if (data.loc[mask, "training_seed"] >= 0).any():
            data = data.loc[~(mask & (data["training_seed"] < 0))].copy()
    return data


def _load_and_validate(inputs: list[Path], config: dict) -> pd.DataFrame:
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
        "length",
        "reference_length",
        "gap_percent",
    ]
    if data[required].isna().any().any():
        raise ValueError("Test results contain missing required values")
    data["training_seed"] = data["training_seed"].fillna(-1).astype(int)
    data = _deduplicate_random_baselines(data)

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
    present_methods = set(final["method"].unique())
    for size in config["test_sizes"]:
        size_rows = final.loc[final["size"] == size]
        for method in ("2opt", "random", "dqn"):
            method_rows = size_rows.loc[size_rows["method"] == method]
            if set(method_rows["instance"]) != expected_instances:
                raise ValueError(f"Incomplete {method} test set at size {size}")
        for method in present_methods:
            method_rows = size_rows.loc[size_rows["method"] == method]
            if set(method_rows["instance"]) != expected_instances:
                raise ValueError(f"Incomplete {method} test set at size {size}")
            if method in RL_METHODS:
                for seed in config["training_seeds"]:
                    seed_rows = method_rows.loc[method_rows["training_seed"] == seed]
                    if set(seed_rows["instance"]) != expected_instances:
                        label = "DQN" if method == "dqn" else method
                        raise ValueError(
                            f"Incomplete {label} seed {seed} at size {size}"
                        )
    return data


def _load_training_summaries(
    present_methods: set[str], config: dict, training_dir: Path
) -> tuple[dict[str, float], dict[str, float | None], list[pd.DataFrame]]:
    mean_training: dict[str, float] = {}
    mean_validation: dict[str, float | None] = {}
    all_summaries = []
    for method in RL_METHODS:
        if method not in present_methods:
            continue
        method_rows = []
        for seed in config["training_seeds"]:
            path = training_dir / f"{method}_seed_{seed}_summary.csv"
            if not path.exists():
                raise ValueError(f"Missing training-time record: {path}")
            summary = pd.read_csv(path)
            if len(summary) != 1 or int(summary["seed"].iloc[0]) != seed:
                raise ValueError(f"Invalid training summary: {path}")
            summary = summary.copy()
            summary.insert(0, "method", method)
            if "validation_seconds" not in summary.columns:
                summary["validation_seconds"] = np.nan
            method_rows.append(summary)
        combined = pd.concat(method_rows, ignore_index=True)
        mean_training[method] = float(combined["training_seconds"].mean())
        val_col = combined["validation_seconds"].dropna()
        mean_validation[method] = float(val_col.mean()) if not val_col.empty else None
        all_summaries.append(combined)
    return mean_training, mean_validation, all_summaries


def _paired_comparison(
    wide: pd.DataFrame,
    left: str,
    right: str,
    hypothesis: str,
    size: int,
    rng: np.random.Generator,
    samples: int,
) -> dict:
    paired = wide[[left, right]].dropna()
    differences = (paired[left] - paired[right]).to_numpy()
    low, high = confidence_interval(differences, rng, samples)
    return {
        "size": size,
        "hypothesis": hypothesis,
        "left_method": left,
        "right_method": right,
        "instances": len(differences),
        "mean_difference": float(differences.mean()),
        "ci_low": low,
        "ci_high": high,
        "supported": bool(high < 0),
        "left_worse_count": int((differences > 0).sum()),
        "left_better_count": int((differences < 0).sum()),
    }


def _plot_convergence(
    data: pd.DataFrame,
    methods: tuple[str, ...],
    sizes: list[int],
    budget: int,
    output_dir: Path,
    stem: str,
    early_limit: int | None = None,
    metric: str = "gap_percent",
    ylabel: str = "Mean gap (%)",
    show_bounds: bool = False,
) -> None:
    sub = data.loc[data["method"].isin(methods)]
    if sub.empty:
        return
    curves = sub.groupby(["size", "method", "iteration"], as_index=False)[metric].mean()
    figure, axes = plt.subplots(1, len(sizes), figsize=(15, 4))
    for axis, size in zip(np.atleast_1d(axes), sizes, strict=True):
        size_data = sub.loc[sub["size"] == size]
        size_part = curves.loc[curves["size"] == size]
        if show_bounds and not size_data.empty:
            start_mean = float(size_data["starting_length"].mean())
            ref_mean = float(size_data["reference_length"].mean())
            axis.axhline(
                start_mean, color="0.45", linestyle=":", linewidth=1.2, label="nn_start"
            )
            axis.axhline(
                ref_mean, color="0.15", linestyle="--", linewidth=1.2, label="or_tools"
            )
        for method in methods:
            group = size_part.loc[size_part["method"] == method]
            if not group.empty:
                axis.plot(group["iteration"], group[metric], label=method)
        axis.set(title=f"{size} cities", xlabel="Iteration", ylabel=ylabel)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}.png", dpi=150)
    if early_limit is not None:
        for axis in np.atleast_1d(axes):
            axis.set_xlim(0, min(early_limit, budget))
        figure.savefig(output_dir / f"{stem}_early.png", dpi=150)
    plt.close(figure)


def _write_length_summary(data: pd.DataFrame, budget: int, output_dir: Path) -> None:
    """Summarize raw tour-length progression from NN start to the final step."""
    checkpoints = [step for step in (1, 10, 20, 50) if step < budget]
    final_rows = data.loc[data["iteration"] == budget]
    per_instance_final = final_rows.groupby(
        ["size", "instance", "method"], as_index=False
    ).agg(
        starting_length=("starting_length", "mean"),
        reference_length=("reference_length", "mean"),
        final_length=("length", "mean"),
    )
    step_frames = {}
    for step in checkpoints:
        step_df = data.loc[data["iteration"] == step]
        step_frames[step] = (
            step_df.groupby(["size", "instance", "method"])["length"]
            .mean()
            .groupby(["size", "method"])
            .mean()
        )
    rows = []
    for (size, method), group in per_instance_final.groupby(["size", "method"]):
        start_mean = float(group["starting_length"].mean())
        final_mean = float(group["final_length"].mean())
        reduction = start_mean - final_mean
        row = {
            "suite": "position" if method in POSITION_METHODS else "operator",
            "size": size,
            "method": method,
            "mean_starting_length": start_mean,
            "mean_reference_length": float(group["reference_length"].mean()),
        }
        for step in checkpoints:
            row[f"length_step_{step}"] = float(step_frames[step].loc[(size, method)])
        row["mean_final_length"] = final_mean
        row["mean_reduction"] = reduction
        row["mean_reduction_percent"] = 100.0 * reduction / start_mean
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "length_summary.csv", index=False)


def _write_operator_applied_summary(data: pd.DataFrame, output_dir: Path) -> None:
    """Compare total operator selections with actually applied improving moves."""
    rl_data = data.loc[data["method"].isin(RL_METHODS)].copy()
    if rl_data.empty:
        return
    rl_data["applied_int"] = rl_data["applied"].astype(bool).astype(int)
    grouped = rl_data.groupby(
        ["method", "training_seed", "operator"], as_index=False
    ).agg(
        total_choices=("operator", "count"),
        applied_choices=("applied_int", "sum"),
    )
    grouped["applied_rate_percent"] = (
        100.0 * grouped["applied_choices"] / grouped["total_choices"]
    )
    grouped.to_csv(output_dir / "operator_applied_summary.csv", index=False)


def _plot_operator_choices(data: pd.DataFrame, output_dir: Path) -> None:
    rl_present = [m for m in RL_METHODS if m in set(data["method"].unique())]
    if not rl_present:
        return
    figure, axes = plt.subplots(
        1, len(rl_present), figsize=(6 * len(rl_present), 4), squeeze=False
    )
    for axis, method in zip(axes[0], rl_present, strict=True):
        choices = data.loc[data["method"] == method]
        frequencies = (
            choices.groupby(["iteration", "operator"]).size().unstack(fill_value=0)
        )
        frequencies = frequencies.div(frequencies.sum(axis=1), axis=0)
        frequencies.plot.area(ax=axis)
        axis.set(
            title=method,
            xlabel="Iteration",
            ylabel="Fraction of choices",
            ylim=(0, 1),
        )
    figure.tight_layout()
    figure.savefig(output_dir / "operator_choices.png", dpi=150)
    plt.close(figure)


def _plot_gap_vs_evaluations(
    summary_df: pd.DataFrame, sizes: list[int], output_dir: Path
) -> None:
    figure, axes = plt.subplots(1, len(sizes), figsize=(15, 4.2))
    for axis, size in zip(np.atleast_1d(axes), sizes, strict=True):
        part = summary_df.loc[summary_df["size"] == size]
        for _, row in part.iterrows():
            marker = "^" if row["suite"] == "position" else "o"
            axis.scatter(
                row["mean_evaluated_moves"],
                row["mean_gap_percent"],
                marker=marker,
                s=75,
                alpha=0.9,
                label=row["method"],
            )
        axis.set_xscale("log")
        axis.grid(True, which="both", linestyle=":", alpha=0.4)
        axis.set(
            title=f"{size} cities",
            xlabel="Mean evaluated moves (log scale)",
            ylabel="Mean final gap (%)",
        )
        axis.legend(loc="center left", fontsize=8, framealpha=0.9)
    figure.tight_layout()
    figure.savefig(output_dir / "gap_vs_evaluations.png", dpi=150)
    plt.close(figure)


def build_assets(
    inputs: list[Path], output_dir: Path, config: dict, training_dir: Path
) -> None:
    """Summarize saved test episodes and draw the planned comparison figures."""
    data = _load_and_validate(inputs, config)
    final = data.loc[data["iteration"] == config["budget"]].copy()
    present_methods = set(final["method"].unique())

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
                "suite": "position" if method in POSITION_METHODS else "operator",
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
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "method_summary.csv", index=False)

    mean_training, mean_validation, training_tables = _load_training_summaries(
        present_methods, config, training_dir
    )
    if training_tables:
        all_training = pd.concat(training_tables, ignore_index=True)
        all_training.to_csv(output_dir / "agent_training_summary.csv", index=False)
        dqn_only = all_training.loc[all_training["method"] == "dqn"].drop(
            columns=["method"]
        )
        if not dqn_only.empty:
            dqn_only.to_csv(output_dir / "dqn_training_summary.csv", index=False)

    resources = summary_df[
        ["suite", "size", "method", "median_episode_seconds", "mean_evaluated_moves"]
    ].copy()
    resources["mean_training_seconds"] = (
        resources["method"].map(mean_training).fillna(0.0)
    )
    resources["mean_validation_seconds"] = resources["method"].map(mean_validation)
    resources.to_csv(output_dir / "resource_summary.csv", index=False)

    for method in RL_METHODS:
        if method in present_methods:
            seed_summary = (
                final.loc[final["method"] == method]
                .groupby(["size", "training_seed"], as_index=False)["gap_percent"]
                .mean()
            )
            seed_summary.to_csv(output_dir / f"{method}_seed_summary.csv", index=False)

    comparisons = []
    position_comparisons = []
    for size in sorted(final["size"].unique()):
        part = per_instance.loc[per_instance["size"] == size]
        wide = part.pivot(index="instance", columns="method", values="gap_percent")
        for agent, h1, h2, hv in (
            ("dqn", "H1", "H2", "dqn_vs_vnd"),
            ("ppo", "H1_ppo", "H2_ppo", "ppo_vs_vnd"),
        ):
            if agent not in wide:
                continue
            for baseline, hyp in (("2opt", h1), ("random", h2), ("vnd", hv)):
                if baseline in wide:
                    comparisons.append(
                        _paired_comparison(
                            wide,
                            agent,
                            baseline,
                            hyp,
                            size,
                            rng,
                            config["bootstrap_samples"],
                        )
                    )
        if "ppo" in wide and "dqn" in wide:
            comparisons.append(
                _paired_comparison(
                    wide,
                    "ppo",
                    "dqn",
                    "ppo_vs_dqn",
                    size,
                    rng,
                    config["bootstrap_samples"],
                )
            )
        if "position_ppo" in wide and "position_random" in wide:
            position_comparisons.append(
                _paired_comparison(
                    wide,
                    "position_ppo",
                    "position_random",
                    "H_pos",
                    size,
                    rng,
                    config["bootstrap_samples"],
                )
            )
    pd.DataFrame(comparisons).to_csv(output_dir / "paired_comparisons.csv", index=False)
    if position_comparisons:
        pd.DataFrame(position_comparisons).to_csv(
            output_dir / "position_paired_comparisons.csv", index=False
        )

    optimum_rows = []
    baseline_data = data.loc[data["method"].isin(("2opt", "random", "vnd"))]
    for (size, instance, method, seed), group in baseline_data.groupby(
        ["size", "instance", "method", "training_seed"]
    ):
        episode = group.sort_values("iteration")[
            ["iteration", "operator", "applied"]
        ].to_dict("records")
        optimum_rows.append(
            {
                "size": size,
                "instance": instance,
                "method": method,
                "training_seed": seed,
                "first_local_optimum_iteration": first_local_optimum_iteration(
                    episode, method
                ),
            }
        )
    optima = pd.DataFrame(optimum_rows)
    optimum_summary = optima.groupby(["size", "method"], as_index=False).agg(
        episodes=("instance", "count"),
        reached=("first_local_optimum_iteration", "count"),
        median_step=("first_local_optimum_iteration", "median"),
        latest_step=("first_local_optimum_iteration", "max"),
    )
    optimum_summary.to_csv(output_dir / "baseline_optimum_summary.csv", index=False)

    _plot_convergence(
        data,
        OPERATOR_METHODS,
        config["test_sizes"],
        config["budget"],
        output_dir,
        "gap_by_iteration",
        early_limit=50,
    )
    _plot_convergence(
        data,
        POSITION_METHODS,
        config["test_sizes"],
        config["budget"],
        output_dir,
        "position_gap_by_iteration",
    )

    op_per_instance = per_instance.loc[per_instance["method"].isin(OPERATOR_METHODS)]
    figure, axes = plt.subplots(1, len(config["test_sizes"]), figsize=(15, 4))
    for axis, size in zip(np.atleast_1d(axes), config["test_sizes"], strict=True):
        part = op_per_instance.loc[op_per_instance["size"] == size]
        methods = [m for m in OPERATOR_METHODS if m in set(part["method"].unique())]
        axis.boxplot(
            [part.loc[part["method"] == method, "gap_percent"] for method in methods],
            tick_labels=methods,
        )
        axis.set(title=f"{size} cities", ylabel="Final gap (%)")
    figure.tight_layout()
    figure.savefig(output_dir / "gap_distribution.png", dpi=150)
    plt.close(figure)

    _plot_operator_choices(data, output_dir)
    _plot_gap_vs_evaluations(summary_df, config["test_sizes"], output_dir)
    _write_length_summary(data, config["budget"], output_dir)
    _write_operator_applied_summary(data, output_dir)
    _plot_convergence(
        data,
        OPERATOR_METHODS,
        config["test_sizes"],
        config["budget"],
        output_dir,
        "length_by_iteration",
        early_limit=50,
        metric="length",
        ylabel="Mean tour length",
        show_bounds=True,
    )
    _plot_convergence(
        data,
        POSITION_METHODS,
        config["test_sizes"],
        config["budget"],
        output_dir,
        "position_length_by_iteration",
        metric="length",
        ylabel="Mean tour length",
        show_bounds=True,
    )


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
