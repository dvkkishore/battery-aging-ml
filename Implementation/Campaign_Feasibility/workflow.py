"""Reproduce the independent C07 campaign and resource feasibility evidence."""

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from budget import ROOT, WORKSPACE, chronological_inventory, pools, receipt, theoretical_allocations
from design_replay import run_f3, run_f4
from forecast import run as forecasting


def planning(out):
    rows = [
        ("Forecasting point pilot",15,"6 proper fit, 8 separate assessment and 1 repeat visit"),
        ("Forecasting finite-band floor",26,"6 proper fit, 9 usable distinct calibration groups, 8 assessment, 2 new-cell repeats and 1 repeat visit"),
        ("F3 warm-up pilot",16,"10 warm-up runs including 2 replicates, 4 specimens in 2 reserved groups, 2 repeat visits"),
        ("F3 matched comparison",30,"12 fit including 2 replicates, 4 calibration, 12 reserves and 2 repeat visits"),
        ("F4 single balanced contrast pilot",6,"2 pilots, 1 optional repeat, 2 reserve cells and 1 repeat visit"),
        ("F4 disjoint-variance matched panel",40,"18 donors, 8 pilots, 4 optional repeats, 8 reserves and 2 repeat visits"),
    ]
    pd.DataFrame(rows,columns=["scope","scheduled_slots","breakdown"]).to_csv(out/"planning_floors.csv",index=False)
    alternatives=[
        (30,"Forecasting prioritized",30,0,0,"Finite bands require nine clean, independently usable calibration conditions"),
        (40,"Three pilot decisions",15,16,6,"Only a point-forecast and early design pilot; independent validation is still small"),
        (50,"Forecasting plus condition-selection pilot",30,16,0,"Four slots left; no stand-alone six-slot allocation pilot"),
        (50,"Forecasting plus balanced allocation pilot",30,0,6,"Fourteen slots left; no stand-alone sixteen-slot F3 pilot"),
        (50,"Point forecasting plus variance-aware F4",15,0,40,"Total exceeds 50 when the roles remain disjoint"),
    ]
    scenarios=[]
    for cap,label,b1,f3,f4,notes in alternatives:
        scenarios.append(dict(budget=cap,portfolio=label,forecast_slots=b1,f3_slots=f3,f4_slots=f4,
                              total_used=b1+f3+f4,unallocated=cap-b1-f3-f4,feasible=cap>=b1+f3+f4,notes=notes))
    pd.DataFrame(scenarios).to_csv(out/"portfolio_options.csv",index=False)
    risks=[]
    for n in (6,8,10,12,30,40,50,59):
        risks.append(dict(independent_clearances=n,upper95_zero_events=1-.05**(1/n)))
    pd.DataFrame(risks).to_csv(out/"risk_floors.csv",index=False)
    assert math.ceil(math.log(.05)/math.log(.95))==59


def run(workspace,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"source_hashes.json").write_text(json.dumps(receipt(workspace),indent=2)+"\n",encoding="utf-8")
    allocations=theoretical_allocations()
    allocations.to_csv(out/"total_allocations.csv",index=False)
    kit,isu,stro=pools(workspace)
    chronological_inventory(kit,stro).to_csv(out/"recorded_chronology.csv",index=False)
    planning(out)
    forecasting({"kit":kit,"isu_short":isu},out)
    design=workspace/"Results/Tables/Condition_Selection"
    pool=pd.read_csv(design/"kit_pool.csv").loc[lambda f:f.complete_triplicate].copy()
    run_f3(pool,out)
    run_f4(pool,pd.read_csv(workspace/"Results/Tables/Specimen_Allocation/f4_kit_contrasts.csv"),out)
    c06d=pd.read_csv(workspace/"Results/Tables/Knowledge_Reuse/Advanced_Comparisons/summary.csv")
    c06d.loc[c06d.scenario.eq("clean")&c06d.method.isin(
        ["C06C_Ridge","ssl_local","calendar_sqrt_residual_Ridge","source_prior_update"]
    )].to_csv(out/"prior_method_evidence.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace",type=Path,default=WORKSPACE)
    cli.add_argument("--out",type=Path,default=ROOT.parents[1] / ".replay/Campaign_Feasibility")
    args=cli.parse_args()
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        run(args.workspace,args.out)
    print(f"C07 numerical replay completed in {time.perf_counter()-start:.1f} s",flush=True)
