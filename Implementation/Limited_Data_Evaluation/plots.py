"""Comparison figures for the four validation deliverables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COLORS = {"persistence": "#676767", "linear_regression": "#246484", "gaussian_process": "#ba5327",
          "physical_continuation": "#333333", "persistence_point": "#777777",
          "persistence_lower_bound": "#358a82", "linear_lower_bound": "#246484", "gpr_lower_bound": "#ba5327"}
LABELS = {"persistence": "Persistence", "linear_regression": "Reference LR", "gaussian_process": "Augmented GP",
          "physical_continuation": "Physical continuation", "persistence_point": "Persistence point",
          "persistence_lower_bound": "Persistence lower bound", "linear_lower_bound": "Reference LR lower bound",
          "gpr_lower_bound": "Augmented GP lower bound"}


def learning(out):
    a = pd.read_csv(out / "a_learning_curves.csv")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for model, g in a.groupby("model"):
        curve = g.groupby("budget")
        n = curve.mae_pp.mean().index
        axs[0].plot(n, curve.mae_pp.mean(), "o-", color=COLORS[model], label=LABELS[model])
        axs[0].fill_between(n, curve.mae_pp.quantile(.1), curve.mae_pp.quantile(.9), color=COLORS[model], alpha=.12)
        axs[1].plot(n, curve.coverage.mean(), "o-", color=COLORS[model])
        axs[2].plot(n, curve.width_pp.mean(), "o-", color=COLORS[model])
        if model == "gaussian_process":
            axs[1].plot(n, curve.native_coverage.mean(), "s--", color=COLORS[model], label="GP native")
            axs[2].plot(n, curve.native_width_pp.mean(), "s--", color=COLORS[model])
    axs[0].legend(frameon=False, fontsize=9)
    axs[1].legend(frameon=False, fontsize=9, loc="lower right")
    axs[1].axhline(.9, ls=":", color="#555")
    axs[1].set_ylim(.4, 1.01)
    for ax, title in zip(axs, ("Held-condition MAE (pp)", "Observed interval coverage", "Mean interval width (pp)")):
        ax.set_ylabel(title)
        ax.set_xlabel("Development specimens, including calibration")
        ax.set_xticks([12, 20, 30, 40, 50])
        ax.grid(alpha=.22)
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)


def sensitivity(out):
    source = pd.read_csv(out / "c_inputs_sensitivity.csv")
    label = pd.read_csv(out / "c_labels_sensitivity.csv")
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.1), layout="constrained")
    specs = [
        (source, "capacity_noise", "Input capacity noise", "Reading SD (%)"),
        (source, "origin_capacity_bias", "Input origin capacity bias", "Magnitude (% reading)"),
        (source, "capacity_quantization", "Input capacity quantization", "Full step (mAh)"),
        (source, "capacity_linear_drift", "Input capacity drift", "Gain change per 28 d (%)"),
        (source, "thermal_bias", "Input temperature bias", "Magnitude (°C)"),
        (label, "reference_independent_noise", "Label-only reference noise", "Reading SD (%)"),
    ]
    for ax, (table, key, title, xlabel) in zip(axs.ravel(), specs):
        for model, group in table.loc[table.scenario.eq(key)].groupby("model"):
            curve = group.groupby("level").shift_p90_pp.max()
            ax.plot(curve.index, curve, "o-", color=COLORS[model], label=LABELS[model], ms=4)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Largest draw 90th pct. shift (pp)")
        ax.grid(alpha=.22)
        ax.axhline(.25, color="#666", ls=":", lw=1)
        ax.axhline(.5, color="#999", ls=":", lw=1)
    axs[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "measurement_sensitivity.png", dpi=180)
    plt.close(fig)

    a = pd.read_csv(out / "c_feature_ablations.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    names = [name.replace("_", " ") for name in a.arm]
    ax.barh(names[::-1], a.mae_pp.iloc[::-1], color=["#ba5327" if x == "full" else "#246484" for x in a.arm.iloc[::-1]])
    ax.set_xlabel("Held-condition MAE (retention pp)")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(out / "measurement_groups.png", dpi=180)
    plt.close(fig)


def risk(out):
    frame = pd.read_csv(out / "d_risk_savings.csv")
    frame = frame.loc[frame.missing_outcome_scenario.eq("all_unobserved_adverse")]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    for ax, (threshold, group) in zip(axs.ravel(), frame.groupby("threshold_pp")):
        for policy, part in group.groupby("policy"):
            band = part.loc[part.shorten_cells.gt(0)].sort_values("planned_exposure_days_proxy")
            ax.plot(band.planned_exposure_days_proxy, 100 * band.false_per_clearance, "o-",
                    color=COLORS[policy], ms=4, label=LABELS[policy])
            if policy == "gpr_lower_bound":
                ax.plot(band.planned_exposure_days_proxy, 100 * band.condition_upper95_per_clearance_group,
                        "x--", color=COLORS[policy], ms=4, alpha=.7, label="GP condition upper bound")
        ax.set_title(f"Acceptance threshold {threshold:g}% of baseline")
        ax.set_xlabel("Nominal remaining exposure skipped (cell-days)")
        ax.set_ylabel("False-clearance rate or upper bound (%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.22)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    shown = [(h, s) for h, s in zip(handles, labels) if s != LABELS["physical_continuation"]]
    axs[0, 0].legend(*(zip(*shown)), frameon=False, fontsize=8)
    fig.savefig(out / "risk_savings.png", dpi=180)
    plt.close(fig)


def run(out):
    learning(out)
    sensitivity(out)
    risk(out)
