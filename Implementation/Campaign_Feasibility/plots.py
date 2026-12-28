"""Compare matched total budgets and the stages at which evidence matures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from budget import ROOT


COLORS={"A_LR":"#2b7061","A_Ridge":"#7861a0","A_GPR":"#b56b32","B_selected":"#28517a",
        "A_persistence":"#6c7484","random":"#6c7484","fixed_maximin":"#2b7061","gpr_ivr":"#28517a",
        "balanced":"#2b7061","shrunk_variance":"#28517a"}
LABELS={"A_LR":"Track A · LR","A_Ridge":"Track A · Ridge","A_GPR":"Track A · GP","B_selected":"Track B",
        "A_persistence":"Persistence","random":"Random","fixed_maximin":"Fixed maximin","gpr_ivr":"GP variance",
        "balanced":"Balanced","shrunk_variance":"Shrunk variance"}


def save(fig,out,title):
    fig.savefig(out/f"{title}.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


def forecast(out):
    table=pd.read_csv(out/"forecast_summary.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    for row,(dataset,title) in zip(axes,(("kit","KIT"),("isu_short","ISU short"))):
        for ax,wave in zip(row,(1,2)):
            part=table[table.dataset.eq(dataset)&table.wave.eq(wave)&table.scenario.eq("clean")
                       &table.clock.eq("assumed_successive")&table.report_delay_days.eq(0)]
            for method,group in part.groupby("method"):
                ax.plot(group.budget,group.median_mae_pp,"o-",color=COLORS[method],label=LABELS[method])
                if method in ("A_LR","B_selected"):
                    ax.fill_between(group.budget,group.mae_q25_pp,group.mae_q75_pp,alpha=.12,color=COLORS[method])
            ax.set(title=f"{title} · assessment wave {wave}",xlabel="Total scheduled slots",ylabel="MAE (pp)",
                   xticks=[30,40,50])
            ax.grid(alpha=.22)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=5,loc="outside upper center")
    save(fig,out,"forecast_by_total_budget")

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    primary=table[table.method.eq("B_selected")&table.clock.eq("assumed_successive")
                  &table.wave.eq(2)&~table.scenario.eq("issue_bias_0.25pct")]
    for ax,(dataset,display) in zip(axes,(("kit","KIT"),("isu_short","ISU short"))):
        for (lag,scenario),frame in primary[primary.dataset.eq(dataset)].groupby(["report_delay_days","scenario"]):
            ax.plot(frame.budget,frame.finite_replays/frame.replays,"o-" if not lag else "s--",
                    label=f"{'Clean' if scenario=='clean' else 'Issue loss'} · +{lag} d")
        ax.set(title=display,xlabel="Total scheduled slots",ylabel="Fraction of finite-band replays",
               xticks=[30,40,50],ylim=(-.04,1.04))
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8,loc="upper left")
    save(fig,out,"calibration_maturity")


def design(out):
    f3=pd.read_csv(out/"f3_budget_results.csv")
    f4=pd.read_csv(out/"f4_budget_results.csv")
    f3=f3[f3.scenario.eq("clean")&f3.report_delay_days.eq(0)]
    f4=f4[f4.scenario.eq("clean")&f4.total_slots_booked.eq(f4.budget)]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for policy,frame in f3.groupby("policy"):
        vals=frame.groupby("budget")[["mae_pp","slots_unspent_at_3pp"]].median()
        hit=frame.slots_at_3pp.notna().groupby(frame.budget).mean()
        axes[0].plot(vals.index,vals.mae_pp,"o-",label=LABELS[policy],color=COLORS[policy])
        axes[1].plot(hit.index,hit,"o-",label=LABELS[policy],color=COLORS[policy])
    for policy,frame in f4.groupby("policy"):
        vals=frame.groupby("budget").mae_pp.median()
        axes[2].plot(vals.index,vals,"o-",label=LABELS[policy],color=COLORS[policy])
    for ax,title,y in zip(axes,("F3 final accuracy","F3 attainment","F4 matched contrasts"),
                          ("Held-condition MAE (pp)","Fraction reaching 3 pp","Held-contrast MAE (pp)")):
        ax.set(title=title,xlabel="Total scheduled slots",ylabel=y,xticks=[30,40,50])
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    save(fig,out,"experimental_efficiency")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=ROOT.parents[1] / ".replay/Campaign_Feasibility")
    args=cli.parse_args()
    forecast(args.out)
    design(args.out)
