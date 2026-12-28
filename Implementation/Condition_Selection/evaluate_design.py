"""Summarize paired replay performance and plot fixed-budget tradeoffs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"random": "#7a7a7a", "fixed_maximin": "#236589", "gpr_ivr": "#b55328",
          "balanced": "#236589", "shrunk_variance": "#b55328"}
LABELS = {"random": "Random", "fixed_maximin": "Fixed maximin", "gpr_ivr": "GP variance reduction",
          "balanced": "Balanced", "shrunk_variance": "Shrunk variance"}
TARGET_MAE = 3.0
F3_METRICS = ["mae_pp", "rmse_pp", "bias_pp", "latent_variance_pp2", "fraction_prior_variance_removed",
              "assessment_day", "released_runs", "pending_runs", "planned_channel_days"]
F4_METRICS = ["mae_pp", "rmse_pp", "bias_pp", "latent_se_pp", "predictive_width_pp", "coverage",
              "assessment_day", "planned_channel_days"]


def summarize(table, keys, metrics):
    grouped = table.groupby(keys, sort=True)
    stats = grouped[metrics].agg(["mean", "median", lambda rows: rows.quantile(.10), lambda rows: rows.quantile(.90)])
    names = {"<lambda_0>": "q10", "<lambda_1>": "q90"}
    stats.columns = [f"{column}_{names.get(stat, stat)}" for column, stat in stats.columns]
    return stats.join(grouped.size().rename("replay_count")).reset_index()


def paired(table, keys, reference, fields):
    control = table.loc[table.policy.eq(reference), keys + fields]
    compared = table.loc[~table.policy.eq(reference), keys + ["policy"] + fields]
    merged = compared.merge(control, on=keys, suffixes=("", "_ref"), validate="many_to_one")
    for field in fields:
        merged[f"delta_{field}"] = merged[field] - merged.pop(f"{field}_ref")
    return merged


def efficiency_f3(data):
    rows = []
    for (replay, fold, delay, policy), group in data.groupby(["replay", "holdout_fold", "report_delay_days", "policy"]):
        order = group.sort_values("committed_runs")
        x = order.committed_runs.to_numpy()
        reached = order.loc[order.mae_pp.le(TARGET_MAE)]
        rows.append({
            "replay": replay, "holdout_fold": fold, "report_delay_days": delay, "policy": policy,
            "mean_mae_over_budget_range_pp": np.trapezoid(order.mae_pp, x) / (x[-1] - x[0]),
            "target_mae_pp": TARGET_MAE, "attained": not reached.empty,
            "first_runs_at_target": reached.committed_runs.iloc[0] if not reached.empty else np.nan,
            "first_day_at_target": reached.assessment_day.iloc[0] if not reached.empty else np.nan,
        })
    return pd.DataFrame(rows)


def f4_replays(data):
    records = []
    for (replay, policy, budget), group in data.groupby(["replay", "policy", "committed_runs"]):
        e = group.error_pp
        records.append({
            "replay": replay, "policy": policy, "committed_runs": budget, "contrasts": len(group),
            "mae_pp": e.abs().mean(), "rmse_pp": np.sqrt(e.pow(2).mean()), "bias_pp": e.mean(),
            "latent_se_pp": np.sqrt(group.estimated_contrast_variance_pp2).mean(),
            "predictive_width_pp": (group.predictive_high_pp - group.predictive_low_pp).mean(),
            "coverage": group.reserved_covered.mean(), "assessment_day": group.assessment_day.iloc[0],
            "planned_channel_days": group.planned_channel_days.iloc[0],
        })
    return pd.DataFrame(records)


def draw_curves(ax, table, metric, ylabel, band=False, x="committed_runs"):
    for policy, group in table.groupby("policy", sort=False):
        group = group.sort_values(x)
        color = COLORS[policy]
        ax.plot(group[x], group[f"{metric}_mean"], "o-", color=color, label=LABELS[policy], lw=1.7, ms=4)
        if band:
            ax.fill_between(group[x], group[f"{metric}_q10"], group[f"{metric}_q90"], color=color, alpha=.12)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.22)
    ax.set_axisbelow(True)


def plot_f3(summary, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    complete = summary.loc[summary.snapshot.eq("completed_budget") & summary.report_delay_days.eq(0)]
    decisions = summary.loc[summary.snapshot.eq("decision")]
    draw_curves(axes[0, 0], complete, "mae_pp", "Held-condition MAE (pp)", band=True)
    draw_curves(axes[0, 1], complete, "fraction_prior_variance_removed", "Fraction of prior variance removed")
    for ax, delay in zip(axes[1], (0, 7)):
        subset = decisions.loc[decisions.report_delay_days.eq(delay)]
        draw_curves(ax, subset, "mae_pp", "MAE using released outcomes (pp)", x="assessment_day_mean")
        ax.set_title(f"At commitment · {delay}-day reporting delay")
        ax.set_xlabel("Mean replay day")
    axes[0, 0].set_title("After all budgeted outcomes mature")
    axes[0, 1].set_title("Information on the acquisition grid")
    for ax in axes[0]:
        ax.set_xlabel("Committed specimen runs (28 planned channel-days each)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "f3_resource_efficiency.png", dpi=180)
    plt.close(fig)


def plot_f4(summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    draw_curves(axes[0], summary, "mae_pp", "Contrast MAE vs reserved cells (pp)", band=True)
    draw_curves(axes[1], summary, "latent_se_pp", "Mean model-based contrast SE (pp)")
    draw_curves(axes[2], summary, "coverage", "Coverage of reserved contrasts")
    axes[2].axhline(.9, color="#666", ls="--", lw=1)
    axes[2].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xlabel("Committed specimen runs")
    fig.savefig(out / "f4_resource_efficiency.png", dpi=180)
    plt.close(fig)


def run(out):
    f3 = pd.read_csv(out / "f3_scores.csv")
    f3_summary = summarize(f3, ["snapshot", "report_delay_days", "policy", "committed_runs"], F3_METRICS)
    f3_end = f3.loc[f3.snapshot.eq("completed_budget")]
    f3_keys = ["replay", "holdout_fold", "report_delay_days", "committed_runs"]
    f3_pair = paired(f3_end, f3_keys, "fixed_maximin", ["mae_pp", "fraction_prior_variance_removed"])
    f3_eff = efficiency_f3(f3_end)
    f4 = pd.read_csv(out / "f4_scores.csv")
    f4_unit = f4_replays(f4)
    f4_summary = summarize(f4_unit, ["policy", "committed_runs"], F4_METRICS)
    f4_pair = paired(f4_unit, ["replay", "committed_runs"], "balanced", ["mae_pp", "latent_se_pp", "coverage"])
    area = []
    for (replay, policy), group in f4_unit.groupby(["replay", "policy"]):
        x = group.committed_runs.to_numpy()
        area.append({"replay": replay, "policy": policy,
                     "mean_mae_over_budget_range_pp": np.trapezoid(group.mae_pp, x) / (x[-1] - x[0])})
    for name, table in {
        "f3_summary": f3_summary, "f3_paired": f3_pair, "f3_efficiency": f3_eff,
        "f4_replay_metrics": f4_unit, "f4_summary": f4_summary, "f4_paired": f4_pair,
        "f4_efficiency": pd.DataFrame(area),
    }.items():
        table.to_csv(out / f"{name}.csv", index=False)
    plot_f3(f3_summary, out)
    plot_f4(f4_summary, out)
