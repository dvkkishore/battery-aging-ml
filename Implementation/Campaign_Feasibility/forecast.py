"""Reapply C06C Track A/B to time-gated total-budget forecasting campaigns."""

import numpy as np
import pandas as pd

from budget import DAY, FORECAST, LAGS, REPLAYS, SEED, Y, repeat_rows, slot_rows
from Implementation.External_Validation.experiment import A, Fitted, bounds, select
from Implementation.External_Validation.evaluate import metric, shadow


QUALITY = ("clean","issue_bias_0.25pct","matched_issue_loss_25pct")
MODELS = {"A_persistence":"persistence", "A_LR":"lr", "A_Ridge":"ridge_1", "A_GPR":"gp_full"}
SCHEDULE = {"kit":(14.,31.,49.,21.), "isu_short":(5.,10.,19.,4.6)}


def plan(cells, replay):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,replay]))
    groups=list(rng.permutation(sorted(cells.condition.unique())))
    required=sum(FORECAST[50][:3])
    if len(groups)<required:
        raise ValueError(f"{len(groups)} protocol groups cannot populate {required} assigned roles")
    group_rows={k:g.sort_index() for k,g in cells.groupby("condition")}
    order={k:list(rng.permutation(group_rows[k].index)) for k in groups}
    fit,cal,assess=[FORECAST[50][j] for j in range(3)]
    return [order[g] for g in groups[:fit]], [order[g] for g in groups[fit:fit+cal]], [
        order[g] for g in groups[fit+cal:fit+cal+assess]]


def _record_allocation(ctx,fit,cal,assess,rep,repeat,starts,lag):
    rows=[]
    for role, frame, start in zip(("fit","calibration","assessment","replication"),(fit,cal,assess,rep),starts):
        rows.extend(slot_rows(ctx,role,start,frame,lag))
    rows.extend(repeat_rows(ctx,fit,repeat))
    assert len(rows)==ctx["budget"]
    return rows


def predict(ctx, fit, cal, test, quality, selected, lost, nominal):
    model_fit=Fitted(ctx["dataset"],fit)
    frame=test.copy()
    if quality=="issue_bias_0.25pct":
        frame["origin_retention_pp"] *= 1+(2*(ctx["replay"]%2)-1)*.0025
    valid=~test.index.isin(lost) if quality=="matched_issue_loss_25pct" else np.ones(len(test),dtype=bool)
    cal_used=cal.loc[~cal.index.isin(lost)] if quality=="matched_issue_loss_25pct" else cal
    all_test=pd.concat([cal_used,frame])
    batch=[]
    fit_ready=len(fit)>=6 and fit.condition.nunique()>=4
    for method,key in dict(MODELS,B_selected=selected).items():
        actual_key=key if (fit_ready and key is not None) or key=="persistence" else "persistence"
        values=model_fit.predict(actual_key,all_test)
        radius,groups=bounds(cal_used,values[:len(cal_used)])
        forecast=np.where(valid,values[len(cal_used):],np.nan)
        batch.append(pd.DataFrame(dict(**ctx,scenario=quality,method=method,config=actual_key,
            fallback=key!=actual_key,specimen=test.index,condition=test.condition.to_numpy(),
            actual_pp=test[Y].to_numpy(),prediction_pp=forecast,low_pp=forecast-radius,high_pp=forecast+radius,
            calibration_groups=groups,calibration_board_groups=cal_used.cluster.nunique(),
            calibration_temperature_groups=cal_used.thermal_proxy.nunique(),
            calibration_upper_complete=cal.condition.nunique(),fit_released=len(fit),
            nominal_horizon_days=nominal,followup_days=test.followup_days.to_numpy())))
    return batch


def run(data,out):
    raw,allocations,decisions,selections,maturity=[],[],[],[],[]
    for dataset,cells in data.items():
        for replay in range(REPLAYS):
            fit_order,cal_order,assess_order=plan(cells,replay)
            rng=np.random.default_rng(np.random.SeedSequence([SEED,replay,70]))
            lost=set(cells.index[rng.random(len(cells))<.25])
            for total,(nf,nc,na,nr,overhead) in FORECAST.items():
                f,c,a,r=(cells.loc[ids] for ids in (
                    [q[0] for q in fit_order[:nf]],[q[0] for q in cal_order[:nc]],
                    [q[0] for q in assess_order[:na]],[q[1] for q in fit_order[:nr]]))
                second,early,late,nominal=SCHEDULE[dataset]
                for clock,lag in [("assumed_successive",x) for x in LAGS]+(
                        [("recorded_kit",0)] if dataset=="kit" else []):
                    meta=dict(dataset=dataset,replay=replay,budget=total,clock=clock,report_delay_days=lag)
                    if clock=="recorded_kit":
                        baseline=cells.baseline_s.min()
                        starts=[(k.baseline_s.to_numpy()-baseline)/DAY for k in (f,c,a,r)]
                        assess_days=[(q.cutoff_s.min()-baseline)/DAY for q in (a.iloc[:4],a.iloc[4:])]
                    else:
                        starts=[np.where(np.arange(nf)<int(np.ceil(nf*.6)),0.,second),
                                np.where(np.arange(nc)<int(np.ceil(nc*.6)),0.,second),
                                np.where(np.arange(na)<4,early,late),np.zeros(nr)]
                        assess_days=[early,late]
                    f_ready=starts[0]+f.duration.to_numpy()+lag
                    c_ready=starts[1]+c.duration.to_numpy()+lag
                    allocations.extend(_record_allocation(meta,f,c,a,r,overhead,starts,lag))
                    for scenario in QUALITY:
                        usable_cal=np.isfinite(c_ready)
                        if scenario=="matched_issue_loss_25pct":
                            usable_cal &= ~c.index.isin(lost)
                        dated=np.sort(c_ready[usable_cal])
                        fit_dates=np.sort(f_ready[np.isfinite(f_ready)])
                        cal_day=dated[8] if len(dated)>=9 else np.nan
                        fit_day=fit_dates[5] if len(fit_dates)>=6 else np.nan
                        finite_day=max(fit_day,cal_day) if np.isfinite(cal_day) and np.isfinite(fit_day) else np.nan
                        maturity.append(dict(**meta,scenario=scenario,first_six_fit_day=fit_day,
                                             ninth_calibration_day=cal_day,earliest_both_day=finite_day,
                                             delay_after_late_freeze=max(0.,finite_day-assess_days[1])
                                             if np.isfinite(finite_day) else np.nan))
                    for wave,(test,day) in enumerate(zip((a.iloc[:4],a.iloc[4:]),assess_days),start=1):
                        fit=f.loc[(f_ready<=day)&f[Y].notna()]
                        cal=c.loc[(c_ready<=day)&c[Y].notna()]
                        chosen,scores=select(dataset,fit) if len(fit)>=6 else (None,{})
                        ctx=dict(**meta,wave=wave,freeze_day=day)
                        decisions.append(dict(**ctx,fit_planned=nf,cal_planned=nc,assessment_cases=len(test),
                                        fit_released=len(fit),cal_released=len(cal),selected=chosen or "",
                                        fit_ids=",".join(fit.index),calibration_ids=",".join(cal.index)))
                        selections.extend(dict(**ctx,config=key,inner_macro_mae_pp=value,selected=key==chosen)
                                          for key,value in scores.items())
                        for scenario in QUALITY:
                            raw.extend(predict(ctx,fit,cal,test,scenario,chosen,lost,nominal))
        print(f"Forecasting campaigns complete: {dataset}",flush=True)
    for name,value in (("forecast_slots",allocations),("forecast_decisions",decisions),
                       ("forecast_selection",selections),("forecast_maturity_gate",maturity)):
        pd.DataFrame(value).to_csv(out/f"{name}.csv",index=False)
    predictions=pd.concat(raw,ignore_index=True)
    predictions.to_csv(out/"forecast_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summarize(predictions,out)


def summarize(predictions,out):
    keys=["dataset","replay","budget","clock","report_delay_days","wave","scenario","method"]
    scores,risk=[],[]
    for fields,frame in predictions.groupby(keys,sort=False):
        ctx=dict(zip(keys,fields))
        scores.append(dict(**ctx,model_fallback=frame.fallback.all(),fit_released=frame.fit_released.iloc[0],
                           calibration_board_groups=frame.calibration_board_groups.iloc[0],
                           calibration_temperature_groups=frame.calibration_temperature_groups.iloc[0],
                           **metric(frame)))
        rules=("bound","point","physical") if ctx["method"]=="A_persistence" else ("bound",)
        for rule in rules:
            for threshold in (90,95):
                for guard in (0.,.5,1.) if rule=="bound" else (0.,):
                    risk.append(dict(**ctx,rule=rule,threshold_pp=threshold,guard_pp=guard,
                                     **shadow(frame,rule,threshold,guard)))
    scores=pd.DataFrame(scores)
    scores.to_csv(out/"forecast_metrics.csv",index=False)
    risk=pd.DataFrame(risk)
    risk.to_csv(out/"forecast_shadow.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    group=[k for k in keys if k!="replay"]
    fmt=scores.groupby(group).agg(
        replays=("assessment_n","size"),assessment_n=("assessment_n","median"),
        missing_outcomes=("missing_outcomes","sum"), median_mae_pp=("mae_pp","median"),
        mae_q25_pp=("mae_pp",lambda x:x.quantile(.25)),mae_q75_pp=("mae_pp",lambda x:x.quantile(.75)),
        median_rmse_pp=("rmse_pp","median"),median_signed_pp=("signed_pp","median"),
        median_fit_released=("fit_released","median"),med_cal_groups=("calibration_groups","median"),
        finite_replays=("coverage","count"),coverage=("coverage","median"),width_pp=("width_pp","median"),
        median_forecast_fraction=("forecast_fraction","median"),fallback_rate=("model_fallback","mean"),
        board_group_floor_pass=("calibration_board_groups",lambda x:x.ge(9).mean()),
        thermal_proxy_floor_pass=("calibration_temperature_groups",lambda x:x.ge(9).mean()))
    fmt.reset_index().to_csv(out/"forecast_summary.csv",index=False)
    base=scores[scores.method.eq("A_LR")]
    challenger=scores[scores.method.eq("B_selected")]
    match=[k for k in keys if k!="method"]
    comparison=challenger.merge(base,on=match,suffixes=("_B","_A"),validate="one_to_one")
    comparison["delta_mae_pp"]=comparison.mae_pp_B-comparison.mae_pp_A
    comparison[match+["delta_mae_pp","model_fallback_B","fit_released_B"]].to_csv(out/"forecast_paired.csv",index=False)
    # Keep the same four late assessment cells across caps to isolate the training-budget effect.
    anchor_keys=["dataset","replay","specimen"]
    late=predictions.loc[predictions.wave.eq(2)&predictions.clock.eq("assumed_successive")
                         &predictions.report_delay_days.eq(0)&predictions.scenario.eq("clean")]
    anchor=late.loc[late.budget.eq(30),anchor_keys].drop_duplicates()
    common=late.merge(anchor,on=anchor_keys,validate="many_to_one")
    common["error_pp"]=common.prediction_pp-common.actual_pp
    same_panel=common.groupby(["dataset","budget","replay","method"]).error_pp.agg(
        scored="count",mae_pp=lambda v:v.abs().mean()).reset_index()
    same_panel.to_csv(out/"forecast_common_panel.csv",index=False)
