"""Plot paired comparisons without pooling different reference horizons."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Data.Preprocessing.extract_waveforms import ROOT


NAMES={"bahrke_calendar":"Bahrke calendar","stroebl_calendar":"Stroebl calendar",
       "isu_short":"ISU short","isu_weekly":"ISU long"}
PALETTE=["#233d60","#bd6a2c","#46745a","#793968","#6c7788","#326e87"]


def save(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=155,bbox_inches="tight")
    plt.close(fig)


def run(out):
    data=pd.read_csv(out/"summary.csv")
    clean=data.loc[data.scenario.eq("clean")]
    fig,axes=plt.subplots(2,4,figsize=(14,6.8),layout="constrained")
    names={"C06C_Ridge":"Reference Ridge","shape_pooled":"Fixed shape","ssl_fit_only":"SSL fit only",
           "ssl_local":"SSL local","ssl_cross":"SSL cross-study","pca_local":"PCA local"}
    for row, regime in zip(axes,("condition","specimen")):
        for ax,(dataset,label) in zip(row,NAMES.items()):
            part=clean.loc[clean.dataset.eq(dataset)&clean.regime.eq(regime)]
            for (method,label_method),color in zip(names.items(),PALETTE):
                curve=part.loc[part.method.eq(method)].sort_values("cap")
                if curve.empty:
                    continue
                ax.plot(curve.cap,curve.median_mae_pp,"o-",lw=1.5,color=color,label=label_method)
            if part.empty:
                ax.text(.5,.5,"Unsupported",ha="center",transform=ax.transAxes,color="#686b70")
            ax.set(xlabel="Development specimens",ylabel="MAE (pp)",title=f"{label} · {regime}",xticks=[12,30,50])
            ax.grid(alpha=.22)
    handles,labels=axes[1,1].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=6,loc="outside upper center")
    save(fig,out,"representation_learning")

    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    models={"target_LR":"Target LR","target_Ridge":"Target Ridge","target_GPR":"Target GP",
            "source_only":"Source only","fewshot_source_intercept":"Source + intercept",
            "source_prior_update":"Source prior update"}
    target=clean.loc[clean.panel.eq("temperature_transfer")]
    for ax,regime in zip(axes,sorted(target.regime.unique(),key=lambda x:int(x.split("C")[0]))):
        part=target.loc[target.regime.eq(regime)]
        for (code,label),color in zip(models.items(),PALETTE):
            curve=part.loc[part.method.eq(code)].sort_values("cap")
            ax.plot(curve.cap,curve.median_mae_pp,"o-",label=label,color=color)
        ax.set(title=regime.replace("C_target"," °C target"),xlabel="Target development specimens",
               ylabel="MAE (pp)",xticks=[4,8,12])
        ax.grid(alpha=.22)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=6,loc="outside upper center")
    save(fig,out,"fewshot_temperature_transfer")

    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2),layout="constrained")
    robust=data.loc[data.panel.eq("representation")&data.regime.eq("specimen")]
    caps=robust.groupby("dataset").cap.transform("max")
    robust=robust.loc[robust.cap.eq(caps)]
    selected=[("stroebl_calendar",30),("isu_short",50),("bahrke_calendar",12)]
    labels=["Clean","5 mV resolution","5 mV drift","25% V loss","5 mV + Ah bias"]
    codes=["clean","voltage_quantization_5mV","voltage_drift_5mV","voltage_missing_25pct",
           "quantization_and_issue_bias"]
    for ax,(dataset,cap) in zip(axes,selected):
        subset=robust.loc[robust.dataset.eq(dataset)]
        for method,color,label in (("C06C_Ridge",PALETTE[0],"Reference Ridge"),
              ("shape_pooled",PALETTE[1],"Fixed shape"),("ssl_local",PALETTE[2],"SSL local"),
              ("ssl_cross",PALETTE[3],"SSL cross-study"),
              ("calendar_sqrt_residual_Ridge",PALETTE[4],"Calendar prior + Ridge")):
            values=subset.loc[subset.method.eq(method)].set_index("scenario").reindex(codes)
            if values.median_mae_pp.notna().any():
                ax.plot(np.arange(len(labels)),values.median_mae_pp,"o-",label=label,color=color)
        ax.set(title=f"{NAMES[dataset]} · {cap} development",ylabel="MAE (pp)",
               xticks=np.arange(len(labels)),xticklabels=labels)
        ax.tick_params(axis="x",labelrotation=30)
        ax.grid(alpha=.22)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=5,loc="outside upper center")
    save(fig,out,"measurement_stress")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=ROOT / ".replay/Knowledge_Reuse/Advanced_Comparisons")
    run(cli.parse_args().out)
