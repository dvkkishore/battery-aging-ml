"""Compare calendar experiment designs on observable outcomes and reserved cells."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from experiment import SEED
from Data.Preprocessing.prepare_external import Y


def f3(dataset, cells):
    results, manifest = [], []
    pools = {name: group.sort_values("specimen") for name,group in cells.groupby("condition") if len(group)>=2}
    if len(pools) < 6:
        return results, manifest
    names = sorted(pools)
    geometry = np.array([pools[name][["nominal_temp_c","storage_soc_pct"]].iloc[0].to_numpy(float)
                         for name in names])
    geometry = (geometry-geometry.min(0))/np.maximum(np.ptp(geometry,axis=0),1e-8)
    dist = cdist(geometry,geometry)
    kernel = np.exp(-dist**2/(2*.5**2))
    for seed in range(24):
        rng = np.random.default_rng(SEED+seed)
        perm = rng.permutation(len(names))
        held, first = perm[:2], perm[2:5].tolist()
        available = sorted(perm[5:])
        limit = min(5,len(available))
        sampled = [pools[n].iloc[rng.integers(len(pools[n]))] for n in names]
        y = np.array([row[Y] for row in sampled])
        ready = np.array([row.origin_age_days+row.followup_days for row in sampled])
        held_y = np.array([pools[names[h]][Y].mean() for h in held])
        for policy in ("random","fixed_maximin","gp_ivr"):
            chosen, unrun = first[:], available[:]
            remaining = ready[chosen].max()
            variance0 = None
            for h in held:
                manifest.append(dict(dataset=dataset,replay=seed,policy=policy,role="assessment",
                                     wave=-1,condition=names[h],specimens=",".join(pools[names[h]].specimen)))
            for wave in range(limit+1):
                for chosen_index in chosen if wave==0 else chosen[-1:]:
                    manifest.append(dict(dataset=dataset,replay=seed,policy=policy,role="initial" if wave==0 else "acquired",
                                         wave=wave,condition=names[chosen_index],specimens=sampled[chosen_index].specimen))
                gram = kernel[np.ix_(chosen,chosen)] + .05*np.eye(len(chosen))
                post = kernel-kernel[:,chosen]@np.linalg.solve(gram,kernel[chosen,:])
                residual = y[chosen]-y[chosen].mean()
                pred = y[chosen].mean()+kernel[np.ix_(held,chosen)]@np.linalg.solve(gram,residual)
                total_var = np.mean(np.diag(post)[held])
                if variance0 is None:
                    variance0 = total_var
                results.append(dict(dataset=dataset,replay=seed,policy=policy,wave=wave,n_labels=len(chosen),
                    assumed_ready_days=remaining, held_mae_pp=np.abs(pred-held_y).mean(),
                    held_integrated_variance=total_var, held_variance_reduction=1-total_var/variance0,
                    accumulated_cell_calendar_days=ready[chosen].sum()))
                if not unrun:
                    break
                if policy=="random":
                    new = next(label for label in perm if label in unrun)
                elif policy=="fixed_maximin":
                    new = unrun[int(np.argmax(dist[np.ix_(unrun,chosen)].min(axis=1)))]
                else:
                    # The target grid is the remaining decision domain. Held outcomes and geometry are reserved.
                    gains = (post[np.ix_(unrun,unrun)]**2).mean(axis=0)/(np.diag(post)[unrun]+.05)
                    new = unrun[int(np.argmax(gains))]
                chosen.append(new)
                unrun.remove(new)
                remaining += ready[new]
    return results, manifest


def f4(dataset, cells):
    results, manifest = [], []
    pools = {name: group.sort_values("specimen") for name,group in cells.groupby("condition") if len(group)>=3}
    if len(pools) < 5:
        return results, manifest
    temp = {name: rows.nominal_temp_c.iloc[0] for name,rows in pools.items()}
    soc = {name: rows.storage_soc_pct.iloc[0] for name,rows in pools.items()}
    for t in sorted(set(temp.values())):
        same = sorted([name for name in pools if temp[name]==t],key=soc.get)
        if len(same)<2:
            continue
        low, high = same[0], same[-1]
        donors = [name for name in pools if name not in (low,high)]
        pooled = sum((len(pools[n])-1)*pools[n][Y].var(ddof=1) for n in donors)/sum(len(pools[n])-1 for n in donors)
        # A regularized descriptor from already mature, entirely disjoint donor conditions.
        proxies = []
        for name in (low,high):
            nearest = sorted(donors,key=lambda n: ((temp[n]-temp[name])/25)**2+((soc[n]-soc[name])/100)**2)[:2]
            proxies.append((sum(pools[n][Y].var(ddof=1) for n in nearest)+4*pooled)/6)
        if not np.isfinite(proxies).all() or np.isclose(*proxies,rtol=.05,atol=1e-8):
            continue
        contrast = f"{t:g}C:{soc[high]:g}-{soc[low]:g}pct"
        replay = 0
        rng = np.random.default_rng(SEED)
        for i in range(len(pools[low])):
            for j in range(len(pools[high])):
                l = pools[low].iloc[np.r_[i,rng.permutation([x for x in range(len(pools[low])) if x!=i])]]
                h = pools[high].iloc[np.r_[j,rng.permutation([x for x in range(len(pools[high])) if x!=j])]]
                held = h[Y].iloc[0]-l[Y].iloc[0]
                for policy, extra in (("approximately_balanced",replay % 2),("shrunk_variance_aware",int(np.argmax(proxies)))):
                    for budget in (2,3):
                        n = [1,1]
                        if budget==3:
                            n[extra] += 1
                        fit = [rows.iloc[1:k+1] for rows,k in zip((l,h),n)]
                        estimate = fit[1][Y].mean()-fit[0][Y].mean()
                        v = proxies[0]/n[0]+proxies[1]/n[1]
                        results.append(dict(dataset=dataset,contrast=contrast,replay=replay,policy=policy,budget=budget,
                             actual_held_difference_pp=held,estimated_difference_pp=estimate,abs_error_pp=abs(estimate-held),
                             shrinkage_standard_error_pp=np.sqrt(v),
                             held_proxy_within_90=abs(estimate-held)<=1.645*np.sqrt(v+sum(proxies)),
                             donor_cells=sum(len(pools[q]) for q in donors),n_low=n[0],n_high=n[1]))
                        manifest.append(dict(dataset=dataset,contrast=contrast,replay=replay,policy=policy,budget=budget,
                             low_fit=",".join(fit[0].specimen),high_fit=",".join(fit[1].specimen),
                             low_assessment=l.specimen.iloc[0],high_assessment=h.specimen.iloc[0],
                             donors=",".join(sorted(donors))))
                replay += 1
    return results,manifest


def run(prepared,out):
    eligible = pd.read_csv(prepared/"external_eligibility.csv")
    f3_r,f3_m,f4_r,f4_m = [],[],[],[]
    support = []
    for dataset, group in eligible.groupby("dataset"):
        if dataset not in ("stroebl_calendar","bahrke_calendar"):
            support.append(dict(dataset=dataset, f3=False, f4=False,
                detail="One cycling condition or no verified numerical protocol-to-cell join in the approved summaries"))
            continue
        # Hold a single stage fixed in the Stroebl replay. The acquired stages differ in precision and laboratory assignment.
        strata = group.groupby("stage") if dataset=="stroebl_calendar" else [(0,group)]
        for stage, stratum in strata:
            label = f"{dataset}_stage{stage:g}" if stage else dataset
            scored = stratum[stratum[Y].notna()]
            a,b = f3(label,scored)
            c,d = f4(label,scored)
            f3_r.extend(a); f3_m.extend(b); f4_r.extend(c); f4_m.extend(d)
            replication = scored.groupby("condition").size()
            support.append(dict(dataset=label,f3=bool(a),f4=bool(c),complete_conditions=len(replication),
                conditions_with_two=int((replication>=2).sum()),conditions_with_three=int((replication>=3).sum()),
                detail="Retrospective complete-pool calendar benchmark with reserved cells or conditions"))
    for file, entries in (("design_support",support),("f3_results",f3_r),("f3_manifest",f3_m),
                          ("f4_results",f4_r),("f4_manifest",f4_m)):
        pd.DataFrame(entries).to_csv(out/f"{file}.csv",index=False)
    return pd.DataFrame(f3_r),pd.DataFrame(f4_r)
