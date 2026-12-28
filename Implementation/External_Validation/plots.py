"""Render native-scale comparisons, interval diagnostics, and decision trade-offs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {"A_persistence":"Persistence","A_lr":"Linear","A_ridge_1":"Ridge",
          "A_gp_full":"Augmented GP","B_selected":"Track B"}
COLORS = ("#6b7280","#25746e","#6764a5","#ba7024","#214a86")
NAMES = {"kit":"KIT","bahrke_calendar":"Bahrke calendar","stroebl_calendar":"Stroebl calendar",
         "isu_short":"ISU short","isu_weekly":"ISU long"}


def save(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


def plot(summary, risk, f3, f4, out):
    primary = summary.loc[summary.scope.eq("seen_condition") | summary.regime.eq("condition")]
    clean = primary.loc[primary.scenario.eq("clean")]
    fig,axes = plt.subplots(2,5,figsize=(17,6),layout="constrained")
    for row, regime in zip(axes,("condition","specimen")):
        for ax, dataset in zip(row,NAMES):
            part = clean.loc[clean.dataset.eq(dataset)&clean.regime.eq(regime)]
            for (method,label),color in zip(MODELS.items(),COLORS):
                curve = part.loc[part.method.eq(method)].sort_values("cap")
                if curve.empty:
                    continue
                ax.plot(curve.cap,curve.median_mae_pp,"o-",label=label,color=color)
                ax.fill_between(curve.cap,curve.mae_q25_pp,curve.mae_q75_pp,color=color,alpha=.12)
            if part.empty:
                ax.text(.5,.5,"Unsupported",ha="center",transform=ax.transAxes,color="#6b7280")
            setting = "protocol group" if dataset.startswith("isu_") and regime=="condition" else regime
            ax.set(title=f"{NAMES[dataset]} · {setting}",xlabel="Development specimens",ylabel="MAE (pp)")
            ax.set_xticks([12,20,30,40,50])
            ax.grid(alpha=.22)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=5,loc="outside upper center")
    save(fig,out,"learning_curves")

    fig,axes = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for dataset,label in NAMES.items():
        group=clean.loc[clean.dataset.eq(dataset)&clean.regime.eq("specimen")&clean.method.eq("B_selected")]
        axes[0].plot(group.cap,group.median_coverage,"o-",label=label)
        axes[1].plot(group.cap,group.median_width_pp,"o-",label=label)
    axes[0].axhline(.9,ls="--",color=".45")
    for ax,y in zip(axes,("Median empirical coverage","Median finite width (pp)")):
        ax.set(xlabel="Development specimens",ylabel=y)
        ax.grid(alpha=.22)
    axes[0].legend()
    save(fig,out,"interval_reliability")

    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    stress = primary.loc[primary.regime.eq("specimen")&primary.method.eq("B_selected")&~primary.scenario.eq("clean")]
    scenarios = {"capacity_noise_0.10pct":"0.10% noise","origin_bias_0.25pct":"±0.25% bias",
                 "issue_loss_25pct":"25% issue loss"}
    for dataset,label in NAMES.items():
        dataset_rows=stress.loc[stress.dataset.eq(dataset)]
        if dataset_rows.empty:
            continue
        last=dataset_rows.loc[dataset_rows.cap.eq(dataset_rows.cap.max())].set_index("scenario")
        for ax,metric in zip(axes,("median_shift_p90_pp","median_forecast_fraction")):
            ax.plot(list(scenarios.values()),last.reindex(scenarios)[metric],"o-",label=label)
    for ax,y in zip(axes,("Median 90th pct. prediction shift (pp)","Median fraction with forecast")):
        ax.set(ylabel=y)
        ax.grid(alpha=.22)
    axes[0].legend()
    save(fig,out,"measurement_stress")

    fig,axes = plt.subplots(1,5,figsize=(16,3.8),layout="constrained")
    fig.suptitle("Shadow proposals at an illustrative 95% acceptance threshold")
    choices = risk.loc[risk.regime.eq("specimen")&risk.scenario.eq("clean")&risk.threshold_pp.eq(95)
                       & risk.method.isin(("A_persistence","B_selected"))]
    for ax,(dataset,label) in zip(axes,NAMES.items()):
        group = choices.loc[choices.dataset.eq(dataset)]
        group = group.loc[group.cap.eq(group.cap.max())]
        for (method, rule), frame in group.groupby(["method","rule"]):
            proposing = frame.loc[frame.clearance_groups.gt(0)]
            if proposing.empty:
                continue
            curve = proposing.groupby("guard_pp")[["nominal_clock_units_per_test","group_upper95_per_clearance"]].median()
            name = "Persistence point" if rule=="point" else "Persistence bound" if method=="A_persistence" else MODELS[method]
            color = "#25746e" if rule=="point" else "#6b7280" if method=="A_persistence" else "#214a86"
            ax.plot(curve.nominal_clock_units_per_test,curve.group_upper95_per_clearance,"o-",label=name,color=color)
        ax.set(title=label,xlabel="Nominal native duration per case",ylim=(0,1.05),xlim=(0,None))
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Median upper risk bound among cleared groups")
    axes[0].legend(fontsize=8)
    save(fig,out,"shadow_risk_savings")

    if not f3.empty:
        fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
        for (dataset,policy),frame in f3.groupby(["dataset","policy"]):
            curve=frame.groupby("n_labels")[["held_mae_pp","held_variance_reduction","accumulated_cell_calendar_days"]].mean()
            axes[0].plot(curve.accumulated_cell_calendar_days,curve.held_mae_pp,"o-",label=f"{dataset} · {policy}")
            axes[1].plot(curve.accumulated_cell_calendar_days,curve.held_variance_reduction,"o-")
        for ax,y in zip(axes,("Held-condition MAE (pp)","Model variance reduction")):
            ax.set(xlabel="Retrospective cell-calendar days",ylabel=y)
            ax.grid(alpha=.22)
        axes[0].legend(fontsize=6,ncols=2)
        save(fig,out,"f3_resource_efficiency")
    if not f4.empty:
        fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
        for (dataset,policy),frame in f4.groupby(["dataset","policy"]):
            curve=frame.groupby("budget")[["abs_error_pp","shrinkage_standard_error_pp"]].mean()
            for ax,col in zip(axes,curve.columns):
                ax.plot(curve.index,curve[col],"o-",label=f"{dataset} · {policy}")
        for ax,y in zip(axes,("Absolute held-contrast error (pp)","Prior-based standard error (pp)")):
            ax.set(xlabel="Acquired contrast specimens",ylabel=y,xticks=[2,3])
            ax.grid(alpha=.22)
        axes[0].legend(fontsize=7)
        save(fig,out,"f4_resource_efficiency")
