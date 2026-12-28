"""Cost the existing C04 condition and replicate policies with all reserves paid."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from budget import F3,F4,LAGS,REPLAYS,SEED,Y,repeat_rows,slot_rows
from Implementation.Condition_Selection.condition_design import POLICIES,choose_batch,choose_kernel,factor,geometry,maximin_order,posterior,cho_solve
from Implementation.Specimen_Allocation.allocation import historical_variance,repeat_order
from Implementation.External_Validation.experiment import bounds


QUALITY=("clean","board_label_bias_0.25pct","label_loss_25pct")
PLANNED=28.


def instruments(cells,replay):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,replay,76]))
    return set(cells.specimen[rng.random(len(cells))<.25])


def readout(row,quality,lost):
    if quality=="label_loss_25pct" and row.specimen in lost:
        return np.nan
    sign=2*(int(row.board)%2)-1
    return float(row.target_retention_pp)*(1+sign*.0025 if quality=="board_label_bias_0.25pct" else 1.)


def f3_snapshot(ctx,day,phase,actions,cal,held,truth,kernel,scale,acquisition):
    released=[r for r in actions if r["release_day"]<=day and np.isfinite(r["label_pp"])]
    cal_used=[r for r in cal if r["release_day"]<=day and np.isfinite(r["label_pp"])]
    if not released:
        return dict(**ctx,phase=phase,day=day,committed_fit=len(actions),released_fit=0,
                    released_cal=len(cal_used),total_slots_booked=ctx["reserved_slots"]+len(actions),
                    finite=False)
    observed=[r["site"] for r in released]
    y=np.array([r["label_pp"] for r in released])
    cho=factor(kernel,observed)
    alpha=cho_solve(cho,y-y.mean())
    prediction=y.mean()+kernel[np.ix_(held,observed)]@alpha
    estimate=prediction-truth
    cal_frame=pd.DataFrame({"condition":[r["condition"] for r in cal_used],
                           Y:[r["label_pp"] for r in cal_used]})
    cal_hat=y.mean()+kernel[np.ix_([r["site"] for r in cal_used],observed)]@alpha
    radius,ng=bounds(cal_frame,cal_hat) if cal_used else (np.inf,0)
    var=np.diag(posterior(kernel,observed,acquisition)).mean()
    return dict(**ctx,phase=phase,day=day,committed_fit=len(actions),released_fit=len(released),
                pending_fit=sum(r["release_day"]>day for r in actions),released_cal=ng,
                total_slots_booked=ctx["reserved_slots"]+len(actions),
                assessment_available_day=day+ctx["max_reserved_delay"],
                held_conditions=len(held),mae_pp=np.abs(estimate).mean(),
                rmse_pp=np.sqrt((estimate**2).mean()),signed_pp=estimate.mean(),
                latent_variance_pp2=max(0.,var)*scale**2,variance_removed=1-var,
                finite=np.isfinite(radius),width_pp=2*radius if np.isfinite(radius) else np.nan,
                interval_coverage=(np.abs(estimate)<=radius).mean() if np.isfinite(radius) else np.nan)


def run_f3(pool,out):
    pools={name:list(g.itertuples()) for name,g in pool.groupby("condition")}
    settings=pool.groupby("condition").first().sort_index()
    points=geometry(settings)
    names=settings.index.to_numpy()
    scores,ledger=[],[]
    for replay in range(REPLAYS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,replay,30]))
        lost=instruments(pool,replay)
        permutation=rng.permutation(len(settings))
        # Reserve one condition per nominal temperature first, then two other treatments.
        first=[next(i for i in permutation if settings.nominal_temp_c.iloc[i]==v)
               for v in sorted(settings.nominal_temp_c.unique())]
        held=np.array(first+[i for i in permutation if i not in first][:6-len(first)])
        unused=[i for i in permutation if i not in held]
        cal_sites=unused[:10]
        acquisition=np.array(unused[10:])
        order=maximin_order(points,acquisition)
        random_order=rng.permutation(acquisition)
        specimens={i:[pools[names[i]][j] for j in rng.permutation(3)] for i in range(len(settings))}
        truth=np.array([np.mean([s.target_retention_pp for s in specimens[i][:2]]) for i in held])
        initial=list(order[:8])+list(order[:2])
        warm_items=[specimens[site][int(i>=8)] for i,site in enumerate(initial)]
        for cap,(nf,nc,na,rep_meas) in F3.items():
            for lag in LAGS:
                reserve=[(site,row) for site in held for row in specimens[site][:2]]
                for quality in QUALITY:
                    warm_y=np.array([readout(row,quality,lost) for row in warm_items])
                    valid=np.isfinite(warm_y)
                    kernel,length,scale=choose_kernel(points,np.array(initial)[valid],warm_y[valid])
                    for policy in POLICIES:
                        ctx=dict(budget=cap,replay=replay,report_delay_days=lag,scenario=quality,policy=policy,
                                 reserved_slots=nc+na+rep_meas,kernel_length=length,
                                 max_reserved_delay=max(row.release_age_days for _,row in reserve)+lag)
                        actions,cal=[],[]

                        def row(site, specimen, start, role):
                            return dict(**ctx,role=role,site=int(site),condition=names[site],specimen=specimen.specimen,
                                        start_day=float(start),release_day=start+specimen.release_age_days+lag,
                                        label_pp=readout(specimen,quality,lost),physical_specimen_slot=True)

                        for i,site in enumerate(initial):
                            actions.append(row(site,warm_items[i],0.,"fit_replication" if i>=8 else "fit"))
                        for site in cal_sites[:nc]:
                            cal.append(row(site,specimens[site][0],0.,"calibration"))
                        day=float(np.ceil(max(r["release_day"] for r in actions)))
                        scores.append(f3_snapshot(ctx,day,"mature_prefix",actions,cal,held,truth,kernel,scale,acquisition))
                        while len(actions)<nf:
                            size=min(4,nf-len(actions))
                            pending=[a["release_day"] for a in actions if a["release_day"]>day]
                            while len(pending)+size>8:
                                day=float(np.ceil(min(pending)))
                                pending=[a["release_day"] for a in actions if a["release_day"]>day]
                            priority=random_order if policy=="random" else order
                            chosen=choose_batch(policy,kernel,[a["site"] for a in actions],acquisition,priority,size)
                            for site,_ in chosen:
                                actions.append(row(site,specimens[site][0],day,"fit"))
                            scores.append(f3_snapshot(ctx,day,"commit",actions,cal,held,truth,kernel,scale,acquisition))
                            mature=max([r["release_day"] for r in actions]+[r["release_day"] for r in cal])
                            scores.append(f3_snapshot(ctx,mature,"mature_prefix",actions,cal,held,truth,kernel,scale,acquisition))
                            day+=14
                        ledger.extend(actions+cal)
                        for site,specimen in reserve:
                            ledger.append(row(site,specimen,mature,"assessment"))
                        for item in actions[:rep_meas]:
                            ledger.append(dict(**ctx,role="repeated_reference",site=item["site"],condition=item["condition"],
                                               specimen=item["specimen"],start_day=np.nan,release_day=np.nan,label_pp=np.nan,
                                               physical_specimen_slot=False))
    result=pd.DataFrame(scores)
    result.to_csv(out/"f3_campaign_scores.csv",index=False)
    pd.DataFrame(ledger).to_csv(out/"f3_slots.csv",index=False)
    groups=["budget","replay","report_delay_days","scenario","policy"]
    masked=result.loc[result.phase.eq("mature_prefix")&result.mae_pp.le(3)].copy()
    first=masked.sort_values("total_slots_booked").drop_duplicates(groups)[groups+["total_slots_booked","day"]]
    final=result.loc[result.phase.eq("mature_prefix")&result.total_slots_booked.eq(result.budget)]
    final=final.merge(first.rename(columns={"total_slots_booked":"slots_at_3pp","day":"day_at_3pp"}),on=groups,how="left")
    final["slots_unspent_at_3pp"]=final.budget-final.slots_at_3pp
    final.to_csv(out/"f3_budget_results.csv",index=False)
    print("Condition-selection campaigns complete",flush=True)


def select_f4(pairs):
    return pairs.loc[pairs.eligible&pairs.nominal_temp_c.isin([0,40])
                     &((pairs.aging_v_min.eq(2.5)&pairs.aging_v_max.eq(4.2))
                       | (pairs.aging_v_min.eq(3.249)&pairs.aging_v_max.eq(4.092)))].copy()


def f4_assess(ctx,day,runs,panel,reserve,prior):
    sample={key:[] for key in reserve}
    for row in runs:
        if row["release_day"]<=day and np.isfinite(row["label_pp"]):
            sample[row["condition"]].append(row["label_pp"])
    out=[]
    for pair in panel.itertuples():
        low,high=pair.low_condition,pair.high_condition
        given=[sample[low],sample[high]]
        available=all(given)
        estimate=np.mean(given[1])-np.mean(given[0]) if available else np.nan
        observed=reserve[high].target_retention_pp-reserve[low].target_retention_pp
        variance=(prior[high]/len(given[1])+prior[low]/len(given[0])) if prior is not None and available else np.nan
        margin=ndtri(.95)*np.sqrt(variance+prior[high]+prior[low]) if np.isfinite(variance) else np.nan
        out.append(dict(**ctx,day=day,repeat_committed=sum(r["role"]=="repeat" for r in runs),
            total_slots_booked=ctx["reserved_slots"]+len(runs),contrast=pair.contrast,temperature=pair.nominal_temp_c,
            n_low=len(given[0]),n_high=len(given[1]),actual_pp=observed,estimate_pp=estimate,
            error_pp=estimate-observed,se_pp=np.sqrt(variance),coverage_90=float(abs(estimate-observed)<=margin)
            if np.isfinite(margin) else np.nan))
    return out


def run_f4(pool,pairs,out):
    panel=select_f4(pairs)
    if len(panel)!=4:
        raise ValueError("The fixed extreme-temperature matched panel must have four contrasts")
    panel.to_csv(out/"f4_contrast_panel.csv",index=False)
    targets=sorted(set(panel.low_condition)|set(panel.high_condition))
    settings=pool.groupby("condition").first().sort_index()
    by_condition={name:list(g.itertuples()) for name,g in pool.groupby("condition")}
    rows,ledger=[],[]
    for replay in range(REPLAYS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,replay,40]))
        lost=instruments(pool,replay)
        # Local triplicate assignments use the original C04 pilot/repeat/reserve roles.
        study={key:[by_condition[key][i] for i in rng.permutation(3)] for key in targets}
        rank=list(rng.permutation(targets))
        candidate=settings.loc[~settings.index.isin(targets)&settings.nominal_temp_c.isin([0,40])]
        donors_by_t={t:list(rng.permutation(group.index)) for t,group in candidate.groupby("nominal_temp_c")}
        reserve={name:study[name][2] for name in targets}
        for cap,(nd,_,nr,na,metrology) in F4.items():
            paid=[k for v in donors_by_t.values() for k in v[:nd//6]]
            donors=pool.loc[pool.condition.isin(paid)].copy()
            donor_rows=list(donors.itertuples())
            donor_day=max((row.release_age_days for row in donor_rows),default=0.)
            for quality in QUALITY:
                donors[Y]=[readout(r,quality,lost) for r in donor_rows]
                complete=donors.groupby("condition")[Y].transform("count").eq(3)
                clean=donors.loc[complete]
                per_t=clean.groupby("nominal_temp_c").condition.nunique().reindex([0,40],fill_value=0)
                supported=bool(nd and per_t.ge(3).all())
                prior=None
                if supported:
                    variances=historical_variance(clean).set_index("nominal_temp_c").shrunk_pp2
                    prior=settings.loc[targets,"nominal_temp_c"].map(variances).to_dict()
                for policy in ("balanced","shrunk_variance") if nd else ("balanced",):
                    ctx=dict(budget=cap,replay=replay,scenario=quality,policy=policy,prior_ready=supported,
                             donor_cells=nd,donor_conditions_mature=int(per_t.sum()),reserved_slots=nd+na+metrology)
                    runs=[]
                    actual_policy=policy if supported else "balanced"
                    ordered=repeat_order(actual_policy,rank,panel,prior)

                    def row(specimen,start,role):
                        return dict(**ctx,actual_policy=actual_policy,role=role,specimen=specimen.specimen,
                             condition=specimen.condition,start_day=start,release_day=start+specimen.release_age_days,
                             label_pp=readout(specimen,quality,lost),physical_specimen_slot=True)

                    for item in donor_rows:
                        ledger.append(row(item,0.,"donor"))
                    for condition in targets:
                        runs.append(row(study[condition][0],donor_day,"pilot"))
                    day=max(x["release_day"] for x in runs)
                    rows.extend(f4_assess(ctx,day,runs,panel,reserve,prior))
                    for start in range(0,nr,4):
                        for condition in ordered[start:min(nr,start+4)]:
                            runs.append(row(study[condition][1],day,"repeat"))
                        day=max(x["release_day"] for x in runs)
                        rows.extend(f4_assess(ctx,day,runs,panel,reserve,prior))
                    ledger.extend(runs)
                    ledger.extend(row(v,day,"assessment") for v in reserve.values())
                    ledger.extend(repeat_rows(ctx,pd.DataFrame([study[k][0]._asdict() for k in targets]),metrology))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/"f4_campaign_scores.csv",index=False)
    pd.DataFrame(ledger).to_csv(out/"f4_slots.csv",index=False)
    keys=["budget","replay","scenario","policy","prior_ready","repeat_committed","total_slots_booked"]
    tab=metrics.assign(abs_pp=metrics.error_pp.abs()).groupby(keys).agg(
        mae_pp=("abs_pp","mean"),evaluated_contrasts=("error_pp","count"),mean_se_pp=("se_pp","mean"),
        coverage_90=("coverage_90","mean"),campaign_day=("day","max")).reset_index()
    tab.to_csv(out/"f4_budget_results.csv",index=False)
    print("Specimen-allocation campaigns complete",flush=True)
