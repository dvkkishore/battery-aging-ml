"""Run C06D using locked C06C forecasts and explicit new temperature-transfer panels."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from Data.Preprocessing.extract_waveforms import DATASETS, GRID, PRIOR, ROOT, SHAPE, receipt_path, sha
from Implementation.Knowledge_Reuse.Advanced_Comparisons.models import HORIZON, Y, Masked, adaptation_features, anchored, estimate, interval
from Implementation.Knowledge_Reuse.Advanced_Comparisons.models import matrix, pca_transform, pooled, prior_fade, signature


SEED = 20261218
CAPS = (12,30,50)
FEW_SHOT = {4:(3,1),8:(5,3),12:(8,4)}
RETAINED = {"A_lr":"C06C_LR", "A_ridge_1":"C06C_Ridge", "A_gp_full":"C06C_GPR"}
SCENARIOS = ("clean","voltage_quantization_5mV","voltage_drift_5mV","voltage_missing_25pct",
             "quantization_and_issue_bias")
DONOR = {"stroebl_calendar":"bahrke_calendar","bahrke_calendar":"stroebl_calendar"}


def paired_shapes(shapes):
    paired = {}
    for (dataset,visit),frame in shapes.groupby(["dataset","visit"]):
        paired[(dataset,visit)] = frame.set_index("specimen")[SHAPE].sort_index()
    return paired


def usable(paired,dataset):
    b,i = [paired[(dataset,key)].dropna().index for key in ("baseline","origin")]
    return b.intersection(i)


def waves(paired,dataset,ids,scenario="clean",sign=1,mask=None):
    b,i = [paired[(dataset,key)].reindex(ids).to_numpy().copy() for key in ("baseline","origin")]
    if scenario in ("voltage_quantization_5mV","quantization_and_issue_bias"):
        b,i=[np.round(v/.005)*.005 for v in (b,i)]
    if scenario=="voltage_drift_5mV":
        i += sign*.005*GRID**2
    if scenario=="voltage_missing_25pct":
        i[mask] = np.nan
    return signature(b,i)


def joined_prediction(ctx, method, scenario, test, y, radius, groups, fallback):
    return pd.DataFrame(dict(**ctx,method=method,scenario=scenario,specimen=test.index,
        condition=test.condition.to_numpy(),actual_pp=test[Y].to_numpy(),prediction_pp=y,
        low_pp=y-radius,high_pp=y+radius,calibration_groups=groups,fallback=fallback))


def row_roles(group,cells):
    return [cells.loc[group.loc[group.role.eq(role),"specimen"].tolist()] for role in (
        "fit","calibration","assessment")]


def source_ids(all_ids,count,rng):
    return sorted(rng.choice(sorted(all_ids),size=count,replace=False))


def representation(ctx,fit,cal,test,eligible,paired,prev):
    dataset,regime,fold,draw = (ctx[k] for k in ("dataset","regime","fold","draw"))
    rng = np.random.default_rng(np.random.SeedSequence([SEED,fold,draw]))
    native = usable(paired,dataset)
    held = cal.index.union(test.index)
    pool = native.difference(held)
    if regime=="condition":
        held_conditions=set(cal.condition)|set(test.condition)
        pool = pool.difference(eligible.loc[eligible.condition.isin(held_conditions)].index)
    donor = DONOR.get(dataset)
    donor_ids = usable(paired,donor) if donor else []
    n = min(len(pool),len(donor_ids),24) if donor else min(24,len(pool))
    fit_ids = fit.index.intersection(native)
    cohorts = {}
    if len(fit_ids)>=8:
        cohorts["ssl_fit_only"] = (dataset, sorted(fit_ids))
    if n>=8:
        local = source_ids(pool,n,rng)
        cohorts.update(ssl_local=(dataset,local),pca_local=(dataset,local))
        if donor:
            ids=source_ids(donor_ids,n,rng)
            cohorts.update(ssl_cross=(donor,ids),pca_cross=(donor,ids))
    train_wave = waves(paired,dataset,fit_ids)
    sign = 2*(draw%2)-1
    outage = rng.random(len(test))<.25
    history = []
    fitted_shapes = {}
    timing = []
    for method,(source,ids) in cohorts.items():
        start = time.perf_counter()
        pre = waves(paired,source,ids)
        if method.startswith("ssl"):
            transformer = Masked(pre)
            transform = transformer.transform
        else:
            transform = pca_transform(pre)
        fitted_shapes[method] = transform
        seconds = time.perf_counter()-start
        reconstruction = np.nan
        if method.startswith("ssl"):
            held_ids=test.index.intersection(native)
            if len(held_ids):
                reconstruction=transformer.reconstruct(pre,waves(paired,dataset,held_ids))
        timing.append(dict(**ctx,method=method,component="pretraining",seconds=seconds,
                           held_masked_rmse_scaled=reconstruction))
        for specimen in ids:
            history.append(dict(**ctx,method=method,source=source,specimen=specimen,
                                sources=len(ids),pretraining_seconds=seconds,
                                label_in_proper_fit=source==dataset and specimen in fit.index))
    fitted_shapes["shape_pooled"] = pooled
    predictions=[]
    for method, transform in fitted_shapes.items():
        available = cal.index.intersection(native)
        if len(fit_ids)<4:
            continue
        start = time.perf_counter()
        embedding = pd.DataFrame(transform(train_wave),index=fit_ids)
        # Preserve every proper-fit label even when its optional trace fails screening.
        train = np.column_stack((matrix(fit),embedding.reindex(fit.index).fillna(embedding.median())))
        # Fit once per method. The transform and calibration see no assessment rows during fitting.
        hold_wave = [waves(paired,dataset,test.index,s,sign,outage) for s in SCENARIOS]
        clean_cal = cal.loc[available]
        if len(clean_cal):
            cal_input = np.column_stack((matrix(clean_cal),transform(waves(paired,dataset,available))))
        else:
            cal_input = np.empty((0,train.shape[1]))
        xs = [cal_input]
        indexes = []
        for scenario,w in zip(SCENARIOS,hold_wave):
            frame = test.copy()
            if scenario=="quantization_and_issue_bias":
                frame.loc[:,"origin_retention_pp"] *= 1+sign*.0025
            valid = np.isfinite(w).all(axis=1)
            indexes.append(valid)
            part = np.column_stack((matrix(frame.loc[valid]),transform(w[valid]))) if valid.any() else cal_input[:0]
            xs.append(part)
        yh = estimate("ridge",train,fit[Y],np.vstack(xs))
        cal_pred=pd.Series(index=cal.index,dtype=float)
        cal_pred.loc[available]=yh[:len(clean_cal)]
        missing=cal.index.difference(available)
        if len(missing):
            cal_pred.loc[missing]=estimate("ridge",matrix(fit),fit[Y],matrix(cal.loc[missing]))
        timing.append(dict(**ctx,method=method,component="head_and_prediction",seconds=time.perf_counter()-start))
        radius,groups=interval(cal,cal_pred.to_numpy())
        offset=len(clean_cal)
        for scenario,valid in zip(SCENARIOS,indexes):
            y0,lo0,hi0,g0 = earlier(prev,"A_ridge_1",scenario,test.index)
            yp = y0.copy()
            yp[valid]=yh[offset:offset+valid.sum()]
            offset += valid.sum()
            result = joined_prediction(ctx,method,scenario,test,yp,radius,groups,~valid)
            result.loc[~valid,["low_pp","high_pp","calibration_groups"]] = np.column_stack((lo0,hi0,g0))[~valid]
            predictions.append(result)
    return predictions,history,timing


def earlier(previous,source,scenario,ids):
    condition = "origin_bias_0.25pct" if scenario=="quantization_and_issue_bias" else "clean"
    q=previous.loc[previous.method.eq(source)&previous.scenario.eq(condition)].set_index("specimen").loc[ids]
    return tuple(q[c].to_numpy(copy=True) for c in ("prediction_pp","low_pp","high_pp","calibration_groups"))


def comparators(ctx,fit,cal,test,prev):
    results=[]
    for scenario in SCENARIOS:
        for source,label in RETAINED.items():
            yp,lo,hi,groups=earlier(prev,source,scenario,test.index)
            table=joined_prediction(ctx,label,scenario,test,yp,0,groups,False)
            table["low_pp"],table["high_pp"]=lo,hi
            results.append(table)
    dataset=ctx["dataset"]
    if dataset not in HORIZON:
        return results
    sign=2*(ctx["draw"]%2)-1
    biased=test.assign(origin_retention_pp=test.origin_retention_pp*(1+sign*.0025))
    all_test=pd.concat([cal,test,biased])
    origins=all_test.origin_retention_pp.to_numpy()
    f0=fit.origin_retention_pp.to_numpy()
    context=["nominal_temp_c","storage_soc_pct"]
    x=fit[context+["origin_retention_pp","origin_age_days"]].to_numpy()
    xx=all_test[context+["origin_retention_pp","origin_age_days"]].to_numpy()
    for method,exponent in (("calendar_linear_time",1.),("calendar_sqrt_time",.5),
                            ("calendar_Ridge",0.),("calendar_sqrt_residual_Ridge",.5)):
        future_prior=prior_fade(all_test,dataset,exponent)
        predicted=origins+future_prior
        if "Ridge" in method:
            residual=fit[Y].to_numpy()-f0-prior_fade(fit,dataset,exponent)
            predicted += estimate("ridge",x,residual,xx)
        radius,groups=interval(cal,predicted[:len(cal)])
        for scenario in SCENARIOS:
            start=len(cal)+(len(test) if scenario=="quantization_and_issue_bias" else 0)
            results.append(joined_prediction(ctx,method,scenario,test,
                predicted[start:start+len(test)],radius,groups,False))
    return results


def few_shot(cells):
    """Use complete temperature panels and a reserve of one physical specimen per treatment."""
    outputs,manifest,support=[],[],[]
    for target,target_cells in cells.groupby("nominal_temp_c"):
        source = cells.loc[cells.nominal_temp_c.ne(target)]
        xs=adaptation_features(source)
        ys=source[Y].to_numpy()-source.origin_retention_pp.to_numpy()
        source_coef=anchored(xs,ys,np.zeros(xs.shape[1]),.5)
        for fold in range(4):
            reserve=target_cells.groupby("condition").sample(n=1,random_state=SEED+fold)
            rest=target_cells.drop(reserve.index)
            for draw in range(4):
                rng=np.random.default_rng(np.random.SeedSequence([SEED,fold,draw]))
                order=list(rng.permutation(sorted(rest.index)))
                fit_ids,cal_ids=[],[]
                for cap,(nf,nc) in FEW_SHOT.items():
                    ctx=dict(panel="temperature_transfer",dataset="stroebl_calendar",regime=f"{target:g}C_target",
                             fold=fold,draw=draw,cap=cap)
                    used=set(fit_ids+cal_ids)
                    cal_groups=set(rest.loc[cal_ids,"condition"])
                    add_cal=[]
                    for specimen in order:
                        g=rest.at[specimen,"condition"]
                        if specimen not in used and g not in cal_groups and len(add_cal)<nc-len(cal_ids):
                            add_cal.append(specimen)
                            cal_groups.add(g)
                    add_fit=[i for i in order if i not in used and i not in add_cal][:nf-len(fit_ids)]
                    possible=len(add_fit)+len(fit_ids)==nf and len(add_cal)+len(cal_ids)==nc
                    support.append(dict(**ctx,supported=possible,n_source=len(source),n_assessment=len(reserve),
                                        reason="" if possible else "insufficient fit cells or distinct calibration groups"))
                    if not possible:
                        continue
                    cal_ids+=add_cal
                    fit_ids+=add_fit
                    fit,cal=rest.loc[fit_ids],rest.loc[cal_ids]
                    for role,members in (("source",source),("fit",fit),("calibration",cal),("assessment",reserve)):
                        for item in members.itertuples():
                            manifest.append(dict(**ctx,role=role,specimen=item.specimen,condition=item.condition,
                                                 temperature=item.nominal_temp_c))
                    destination=pd.concat([cal,reserve])
                    x=adaptation_features(fit)
                    dest=adaptation_features(destination)
                    y=fit[Y].to_numpy()-fit.origin_retention_pp.to_numpy()
                    source_at_issue = destination.origin_retention_pp.to_numpy()+dest@source_coef
                    correction=np.mean(y-x@source_coef)
                    point={
                        "target_LR":estimate("lr",matrix(fit),fit[Y],matrix(destination)),
                        "target_Ridge":estimate("ridge",matrix(fit),fit[Y],matrix(destination)),
                        "target_GPR":estimate("gp",matrix(fit),fit[Y],matrix(destination)),
                        "target_delta_mean":destination.origin_retention_pp.to_numpy()+y.mean(),
                        "source_only":source_at_issue,
                        "fewshot_source_intercept":source_at_issue+correction,
                        "same_strength_zero_prior":destination.origin_retention_pp.to_numpy()+dest@anchored(x,y,np.zeros(x.shape[1])),
                        "source_prior_update":destination.origin_retention_pp.to_numpy()+dest@anchored(x,y,source_coef),
                    }
                    for method,value in point.items():
                        radius,ng=interval(cal,value[:len(cal)])
                        outputs.append(joined_prediction(ctx,method,"clean",reserve,value[len(cal):],radius,ng,False))
    return outputs,pd.DataFrame(manifest),pd.DataFrame(support)


KEY=["panel","dataset","regime","fold","draw","cap","method","scenario"]


def summarize(output,pred):
    verify=pred.actual_pp.notna()&pred.prediction_pp.notna()
    observed=pred.loc[verify].copy()
    observed["error"]=observed.prediction_pp-observed.actual_pp
    observed["absolute"]=observed.error.abs()
    observed["squared"]=observed.error**2
    finite=np.isfinite(observed.low_pp)&np.isfinite(observed.high_pp)
    observed["coverage"]=np.where(finite,observed.actual_pp.between(observed.low_pp,observed.high_pp),np.nan)
    observed["width"]=np.where(finite,observed.high_pp-observed.low_pp,np.nan)
    frames=observed.groupby(KEY).agg(n=("error","size"),mae_pp=("absolute","mean"),
        mse_pp2=("squared","mean"),signed_pp=("error","mean"),coverage=("coverage","mean"),
        interval_n=("coverage","count"),width_pp=("width","mean"),fallback_fraction=("fallback","mean"))
    macro=observed.groupby(KEY+["condition"]).absolute.mean().groupby(level=list(range(len(KEY)))).mean()
    frames["macro_mae_pp"]=macro
    frames["rmse_pp"]=np.sqrt(frames.pop("mse_pp2"))
    frames["missing_outcome_n"]=(pred.actual_pp.isna().groupby([pred[c] for c in KEY]).sum())
    frames.reset_index().to_csv(output/"resample_metrics.csv",index=False)
    group_key=["panel","dataset","regime","cap","method","scenario"]
    summary=frames.reset_index().groupby(group_key).agg(splits=("n","size"),median_assessment_n=("n","median"),
        median_mae_pp=("mae_pp","median"),mae_q25_pp=("mae_pp",lambda x:x.quantile(.25)),
        mae_q75_pp=("mae_pp",lambda x:x.quantile(.75)),median_macro_mae_pp=("macro_mae_pp","median"),
        median_rmse_pp=("rmse_pp","median"),median_signed_pp=("signed_pp","median"),
        finite_splits=("coverage","count"),coverage=("coverage","median"),width_pp=("width_pp","median"),
        median_fallback=("fallback_fraction","median"),missing_outcomes=("missing_outcome_n","median"))
    summary.reset_index().to_csv(output/"summary.csv",index=False)
    # Pair only on identical assessment IDs and split. Reused test folds are descriptive replicates.
    merged=frames.reset_index()
    pairs=[]
    for panel,left,right in (
        ("representation","ssl_local","shape_pooled"),("representation","ssl_local","pca_local"),
        ("representation","ssl_cross","ssl_local"),("representation","ssl_cross","pca_cross"),
        ("representation","ssl_fit_only","C06C_Ridge"),("representation","ssl_local","C06C_Ridge"),
        ("representation","calendar_sqrt_residual_Ridge","calendar_Ridge"),
        ("temperature_transfer","source_prior_update","same_strength_zero_prior"),
        ("temperature_transfer","fewshot_source_intercept","target_delta_mean"),
        ("temperature_transfer","source_prior_update","target_Ridge")):
        common=[k for k in KEY if k!="method"]
        rows=merged[merged.panel.eq(panel)]
        a=rows.loc[rows.method.eq(left),common+["mae_pp"]]
        b=rows.loc[rows.method.eq(right),common+["mae_pp"]]
        p=a.merge(b,on=common,suffixes=("_candidate","_control"),validate="one_to_one")
        p["delta_pp"]=p.mae_pp_candidate-p.mae_pp_control
        pairs.append(p.assign(candidate=left,control=right))
    pd.concat(pairs,ignore_index=True).to_csv(output/"paired_deltas.csv",index=False)


def run(prior,shape_dir,out):
    out.mkdir(parents=True,exist_ok=True)
    expected=json.loads((shape_dir/"lineage.json").read_text(encoding="utf-8"))
    for name,digest in expected.items():
        if sha(receipt_path(prior, name))!=digest:
            raise ValueError(f"Changed C06C receipt: {name}")
    cells=pd.read_csv(receipt_path(prior, "prepared/external_eligibility.csv"))
    shapes=paired_shapes(pd.read_csv(shape_dir/"shapes.csv"))
    splits=pd.read_csv(receipt_path(prior, "results/split_manifest.csv"))
    frozen=pd.read_csv(receipt_path(prior, "results/predictions.csv.gz"),low_memory=False)
    keys=["dataset","regime","fold","draw","cap"]
    sub=frozen.loc[frozen.dataset.isin(DATASETS)&frozen.cap.isin(CAPS)&frozen.method.isin(RETAINED)
                   & frozen.scenario.isin(["clean","origin_bias_0.25pct"])]
    old={key:frame for key,frame in sub.groupby(keys)}
    by={name:frame.set_index("specimen",drop=False) for name,frame in cells.groupby("dataset")}
    forecasts,history,timing,support=[],[],[],[]
    for group,manifest in splits.loc[splits.dataset.isin(DATASETS)&splits.cap.isin(CAPS)].groupby(keys):
        ctx=dict(zip(keys,group),panel="representation")
        dataset=ctx["dataset"]
        fit,cal,test=row_roles(manifest,by[dataset])
        assert not fit.index.intersection(cal.index.union(test.index)).size
        a,b,c=representation(ctx,fit,cal,test,by[dataset],shapes,old[group])
        forecasts.extend(a+comparators(ctx,fit,cal,test,old[group]))
        history.extend(b)
        timing.extend(c)
        support.append(dict(**ctx,fit_specimens=len(fit),calibration_specimens=len(cal),assessment_specimens=len(test),
                            native_shape_fit=len(fit.index.intersection(usable(shapes,dataset))),
                            representation_arms=len(set(x.method.iloc[0] for x in a))))
    a,b,c=few_shot(by["stroebl_calendar"].loc[by["stroebl_calendar"][Y].notna()])
    forecasts.extend(a)
    for name,frame in (("pretraining_manifest",pd.DataFrame(history)),("fewshot_manifest",b),
                       ("fewshot_support",c),("representation_support",pd.DataFrame(support)),
                       ("timings",pd.DataFrame(timing))):
        frame.to_csv(out/f"{name}.csv",index=False)
    pred=pd.concat(forecasts,ignore_index=True)
    if pred.duplicated(KEY+["specimen"]).any():
        raise ValueError("Duplicate predictions")
    pred.to_csv(out/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summarize(out,pred)
    print(f"C06D produced {len(pred):,} predictions",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior",type=Path,default=PRIOR)
    cli.add_argument("--prepared",type=Path,default=ROOT / "Data/Preprocessing/Waveform_Features")
    cli.add_argument("--out",type=Path,default=ROOT / ".replay/Knowledge_Reuse/Advanced_Comparisons")
    args=cli.parse_args()
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        run(args.prior,args.prepared,args.out)
    print(f"C06D completed in {time.perf_counter()-start:.1f} s")
