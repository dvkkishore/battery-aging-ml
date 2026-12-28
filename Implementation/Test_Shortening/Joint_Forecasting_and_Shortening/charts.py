"""Comparative learning, instrument stress and shadow decision plots."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


PRIMARY = {"persistence": "last_reference", "linear_regression": "references", "gaussian_process": "full"}
LABELS = {"persistence": "Persistence", "linear_regression": "Reference LR", "gaussian_process": "Augmented GP"}
COLORS = {"persistence": "#676c76", "linear_regression": "#136d89", "gaussian_process": "#98602d"}
PROFILE_NAMES = {"clean": "Recorded", "capacity_joint": "Capacity stack", "instrument_joint": "Instrument stack",
                 "outage_joint": "With issue loss", "outage_joint_recalibrated": "With issue loss, matched calibration"}


def primary(frame):
    return frame.loc[frame.arm.eq(frame.model.map(PRIMARY))]


def organize(axes):
    for ax in np.ravel(axes):
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)


def scenario_legend(fig, include_point=False):
    models = [Line2D([0], [0], color=COLORS[m], marker="o", label=LABELS[m]) for m in LABELS]
    scenarios = [Line2D([0], [0], color="#343946", ls="-", label="Recorded"),
                 Line2D([0], [0], color="#343946", ls="--", label="Outage, matched calibration")]
    if include_point:
        scenarios.append(Line2D([0], [0], color="#28354a", ls="", marker="x", label="Persistence point"))
    fig.legend(handles=models + scenarios, loc="outside upper center", ncol=len(models + scenarios),
               fontsize=8, frameon=False)


def render(metrics, risk, out):
    core = primary(metrics)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.1), layout="constrained")
    specs = [("mae_pp", "MAE (retention pp)"), ("forecast_fraction", "Issue forecasts available"),
             ("finite_band_fraction", "Issue forecasts with finite bands"), ("width_pp", "Finite band width (pp)")]
    for (field, label), ax in zip(specs, axes.ravel()):
        availability = field.endswith("fraction")
        for model, records in core.groupby("model"):
            if availability and model != "persistence":
                continue  # Both availability measures share the same gate across models.
            for profile, line in (("clean", "-"), ("outage_joint_recalibrated", "--")):
                group = records.loc[records.profile.eq(profile)].groupby("budget")[field]
                avg = group.mean()
                ax.plot(avg.index, avg, line, marker="o", markersize=4,
                        color="#222631" if availability else COLORS[model])
        ax.set(ylabel=label, xticks=[12, 20, 30, 40, 50])
    fig.supxlabel("Development cap (fit + calibration)", fontsize=10)
    scenario_legend(fig)
    organize(axes)
    fig.savefig(out / "learning_measurement_calibration.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), layout="constrained")
    for field, ax, title in zip(("shift_p90_pp", "coverage"), axes,
                                ("Prediction sensitivity", "Marginal coverage with frozen calibration")):
        for model, entries in core.loc[core.scenario.eq("origin_capacity_bias")].groupby("model"):
            for budget, line in ((30, "--"), (50, "-")):
                average = entries.loc[entries.budget.eq(budget)].groupby("level")[field].mean()
                ax.plot(average.index, average, line, marker="o", markersize=4, color=COLORS[model],
                        label=f"{LABELS[model]} · cap {budget}")
        if field == "coverage":
            ax.axhline(.9, color="#666", ls=":", lw=1)
        ax.set(xlabel="Origin capacity bias magnitude (% of reading)", title=title,
               ylabel="Mean within-draw 90th percentile shift (pp)" if field == "shift_p90_pp" else "Finite-band coverage")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    organize(axes)
    fig.savefig(out / "measurement_sensitivity.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), layout="constrained", sharex=True, sharey=True)
    selected = primary(risk)
    for ax, threshold in zip(axes.ravel(), (85, 90, 95, 98)):
        base = selected.loc[selected.threshold_pp.eq(threshold) & selected.budget.eq(50)]
        for model, entries in base.loc[base.rule.eq("bound")].groupby("model"):
            for profile, line in (("clean", "-"), ("outage_joint_recalibrated", "--")):
                series = entries.loc[entries.profile.eq(profile)].groupby("guard_pp")
                mean = series[["planned_exposure_days_proxy", "condition_upper95_missing_adverse"]].mean().dropna()
                if len(mean):
                    ax.plot(mean.planned_exposure_days_proxy, 100*mean.condition_upper95_missing_adverse, line,
                            color=COLORS[model], marker="o", ms=4, label=f"{LABELS[model]} · {PROFILE_NAMES[profile]}")
        point = base.loc[base.rule.eq("point") & base.profile.eq("clean")]
        ax.scatter(point.planned_exposure_days_proxy.mean(), 100*point.condition_upper95_missing_adverse.mean(),
                   color="#28354a", marker="x", s=28, label="Persistence point")
        ax.set(title=f"Threshold {threshold}% of baseline", ylim=(0, 104))
        ax.set_xscale("symlog", linthresh=75)
        ticks = [0, 75, 150, 300, 600, 1200, 2400, 4800]
        ax.set_xticks(ticks, labels=[str(value) for value in ticks])
        ax.set_xlim(-4, 5300)
    fig.supxlabel("Nominal exposure-days per assessment draw (linear to 75, logarithmic above)", fontsize=10)
    fig.supylabel("Mean conditional condition upper bound (%)", fontsize=10)
    scenario_legend(fig, include_point=True)
    organize(axes)
    fig.savefig(out / "risk_savings.png", dpi=180)
    plt.close(fig)
