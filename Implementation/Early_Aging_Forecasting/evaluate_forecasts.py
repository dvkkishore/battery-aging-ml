"""Score the fixed-horizon forecasts and draw held-out comparisons."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit_forecasts import ALPHA, MODELS


KEY = ["regime", "input_arm", "model"]
NAMES = {
    "persistence": "Persistence", "linear_trend": "Linear trend", "linear_regression": "Linear regression",
    "ridge": "Ridge", "gaussian_process": "Gaussian process",
}
COLORS = ("#25658e", "#c56628")
ARMS = ("reference", "conditions_exposure")
REGIMES = ("specimen", "condition")


def metrics(group):
    err = group.error_pp
    return {
        "n_specimens": len(group), "n_conditions": group.condition.nunique(),
        "mae_pp": err.abs().mean(), "rmse_pp": np.sqrt(err.pow(2).mean()), "bias_pp": err.mean(),
        "condition_macro_mae_pp": err.abs().groupby(group.condition).mean().mean(),
    }


def interval_metrics(group, low, high, method, regime):
    lo, hi, y = group[low], group[high], group.actual_pp
    covered = y.between(lo, hi)
    if not (lo.notna() & hi.notna()).all():
        raise ValueError(f"{method}: interval missing for an evaluated prediction")
    width = hi - lo
    score = width + (2 / ALPHA) * ((lo - y).clip(lower=0) + (y - hi).clip(lower=0))
    joint = covered.groupby(group.condition).all() if regime == "condition" else None
    return {
        "interval": method, "n_specimens": len(group), "coverage": covered.mean(),
        "mean_width_pp": width.mean(), "mean_interval_score_pp": score.mean(),
        "finite_n": int(np.isfinite(width).sum()),
        "simultaneous_condition_coverage": joint.mean() if joint is not None else np.nan,
    }


def summarize_groups(data, groups):
    return pd.DataFrame([
        {**dict(zip(groups, values)), **metrics(group)}
        for values, group in data.groupby(groups, sort=False)
    ])


def paired_results(data):
    by_condition = data.groupby(KEY + ["condition"]).abs_error_pp.mean()
    comparisons = []
    for (regime, arm, model), group in by_condition.groupby(level=KEY, sort=False):
        baseline = by_condition.loc[(regime, arm, "persistence")]
        series = group.droplevel(KEY)
        pairs = [("vs_persistence", series - baseline)]
        if arm == "conditions_exposure":
            pairs.append(("vs_reference_only", series - by_condition.loc[(regime, "reference", model)]))
        for comparison, delta in pairs:
            comparisons.append({
                "regime": regime, "input_arm": arm, "model": model, "comparison": comparison,
                "n_conditions": len(delta), "mean_delta_mae_pp": delta.mean(), "median_delta_mae_pp": delta.median(),
                "q25_delta_mae_pp": delta.quantile(0.25), "q75_delta_mae_pp": delta.quantile(0.75),
                "conditions_improved": int(delta.lt(-1e-10).sum()), "conditions_worsened": int(delta.gt(1e-10).sum()),
            })
    return pd.DataFrame(comparisons)


def point_plot(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    positions = np.arange(len(MODELS))
    for ax, regime in zip(axes, REGIMES):
        for i, (arm, label) in enumerate(zip(ARMS, ("Reference only", "Conditions + exposure"))):
            scores = summary[(summary.regime == regime) & (summary.input_arm == arm)].set_index("model")
            ax.bar(positions + (i - 0.5) * 0.34, scores.loc[list(MODELS), "mae_pp"],
                   width=0.34, color=COLORS[i], label=label)
        ax.set_title(("Specimen" if regime == "specimen" else "Whole-condition") + " holdout")
        ax.set_xticks(positions, [NAMES[m] for m in MODELS], rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MAE (retention percentage points)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.savefig(out / "comparison_mae.png", dpi=180)
    plt.close(fig)


def errors_plot(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True, sharey=True, layout="constrained")
    palette = {"calendar": "#217a74", "cycle": "#345c9e", "profile": "#b4564c"}
    for i, regime in enumerate(REGIMES):
        for j, arm in enumerate(ARMS):
            ax = axes[i, j]
            view = data[(data.regime == regime) & (data.input_arm == arm)]
            for mode, color in palette.items():
                groups = [view.loc[(view.model == m) & (view.age_mode == mode), "error_pp"] for m in MODELS]
                offset = 0.22 * (list(palette).index(mode) - 1)
                medians = [errors.median() for errors in groups]
                lower = [median - e.quantile(0.10) for e, median in zip(groups, medians)]
                upper = [e.quantile(0.90) - median for e, median in zip(groups, medians)]
                ax.errorbar(np.arange(len(MODELS)) + offset, medians, yerr=[lower, upper],
                            fmt="o", capsize=3, color=color, label=mode.capitalize())
            ax.axhline(0, color="#666666", lw=1, ls="--")
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(("Specimen" if regime == "specimen" else "Whole-condition")
                         + " · " + ("reference only" if j == 0 else "conditions + exposure"))
            ax.set_xticks(range(len(MODELS)), [NAMES[m] for m in MODELS], rotation=25, ha="right")
        axes[i, 0].set_ylabel("Signed error (retention pp)")
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
    fig.suptitle("Median and 10th–90th percentiles of held-out errors")
    fig.savefig(out / "errors_by_aging_mode.png", dpi=180)
    plt.close(fig)


def coverage_plot(intervals, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for ax, regime in zip(axes, REGIMES):
        view = intervals.loc[intervals.regime.eq(regime)]
        for i, arm in enumerate(ARMS):
            subset = view.loc[view.input_arm.eq(arm)]
            for method, marker in (("calibrated", "o"), ("gp_native", "D")):
                X = subset.loc[subset.interval.eq(method)]
                ax.scatter(X.mean_width_pp, X.coverage, color=COLORS[i], marker=marker, s=40,
                           label=("Reference" if i == 0 else "Augmented") + " · " + method.replace("_", " "),
                           alpha=0.85)
        ax.axhline(1 - ALPHA, color="#555555", lw=1, ls="--")
        ax.set_title("Specimen holdout" if regime == "specimen" else "Whole-condition holdout")
        ax.set_xlabel("Mean interval width (retention pp)")
        ax.grid(alpha=0.22)
        ax.set_ylim(0, 1.025)
    axes[0].set_ylabel("Empirical coverage per specimen")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(out / "interval_coverage.png", dpi=180)
    plt.close(fig)


def evaluate(predictions, out):
    data = pd.read_csv(predictions)
    data["error_pp"] = data.prediction_pp - data.actual_pp
    data["abs_error_pp"] = data.error_pp.abs()
    summary = summarize_groups(data, KEY)
    intervals = []
    for key, group in data.groupby(KEY, sort=False):
        info = dict(zip(KEY, key))
        intervals.append({**info, **interval_metrics(group, "lower_pp", "upper_pp", "calibrated", key[0])})
        if key[-1] == "gaussian_process":
            intervals.append({**info, **interval_metrics(group, "gp_lower_pp", "gp_upper_pp", "gp_native", key[0])})
    intervals = pd.DataFrame(intervals)
    outputs = {
        "metrics": summary, "interval_metrics": intervals,
        "metrics_by_age_mode": summarize_groups(data, KEY + ["age_mode"]),
        "metrics_by_condition": summarize_groups(data, KEY + ["condition", "age_mode", "nominal_temp_c"]),
        "metrics_by_outer_fold": summarize_groups(data, KEY + ["outer_fold"]),
        "paired_condition_differences": paired_results(data),
        "largest_errors": data.sort_values("abs_error_pp", ascending=False).groupby(KEY, sort=False).head(3),
    }
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in outputs.items():
        table.to_csv(out / f"{filename}.csv", index=False)
    point_plot(summary, out)
    errors_plot(data, out)
    coverage_plot(intervals, out)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.predictions, args.out)
