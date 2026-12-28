"""Total-slot scenarios and source receipt loading for C07."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
DAY = 86400.
SEED = 20261219
REPLAYS = 12
LAGS = (0,7)
Y = "target_retention_pp"

# fit, calibration, assessment, physical replicate slots, repeated-reference-only slots
FORECAST = {30:(10,9,8,2,1),40:(15,11,10,2,2),50:(20,13,12,3,2)}
# fit includes two warm-up replicate runs; assessment is two specimens per condition.
F3 = {30:(12,4,12,2),40:(20,6,12,2),50:(26,10,12,2)}
# variance donors, required pilots, optional repeat cells, reserve, repeated reference slots
F4 = {30:(0,8,8,8,6),40:(18,8,4,8,2),50:(24,8,8,8,2)}
SOURCES = ("Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv",
           "Results/Tables/Condition_Selection/kit_pool.csv",
           "Results/Tables/Specimen_Allocation/f4_kit_contrasts.csv",
           "Data/Preprocessing/External_Validation/external_eligibility.csv",
           "Data/Preprocessing/External_Validation/stroebl_references.csv",
           "Data/Preprocessing/External_Validation/isu_references.csv",
           "Results/Tables/Knowledge_Reuse/Advanced_Comparisons/summary.csv")


def receipt(workspace):
    results={}
    for name in SOURCES:
        with (workspace/name).open("rb") as f:
            results[name]=hashlib.file_digest(f,"sha256").hexdigest()
    return results


def pools(workspace):
    p=workspace/"Data/Preprocessing/External_Validation"
    kit=pd.read_csv(workspace/"Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv",dtype={"profile_code":str})
    kit["duration"]=(kit.followup_s-kit.baseline_s)/DAY
    kit["issue_duration"]=(kit.cutoff_s-kit.baseline_s)/DAY
    kit["cluster"]=kit.board.astype(str)
    kit["thermal_proxy"]=kit.nominal_temp_c.astype(str)
    kit=kit.set_index("specimen",drop=False)
    ext=pd.read_csv(p/"external_eligibility.csv")
    isu=ext.loc[ext.dataset.eq("isu_short")].copy().set_index("specimen",drop=False)
    ref=pd.read_csv(p/"isu_references.csv")
    first=ref.loc[ref.visit.eq(1)].set_index("specimen").age
    isu["issue_duration"]=first.reindex(isu.index)
    isu["duration"]=isu.issue_duration+isu.followup_days
    isu["cluster"]=pd.NA
    isu["thermal_proxy"]=pd.NA
    stro=ext.loc[ext.dataset.eq("stroebl_calendar")&ext.origin_retention_pp.notna()].copy()
    dates=pd.read_csv(p/"stroebl_references.csv")
    lookup=dates.set_index(["specimen","member"]).date
    for key in ("origin","followup"):
        stro[key+"_date"]=pd.to_datetime(lookup.reindex(pd.MultiIndex.from_frame(
            stro[["specimen",key+"_member"]])).to_numpy(),utc=True)
    return kit,isu,stro


def theoretical_allocations():
    rows=[]
    for cap,(fit,cal,assess,rep,repeat) in FORECAST.items():
        rows.append(dict(branch="forecast",budget=cap,fit_or_pilot_slots=fit,calibration_slots=cal,
                         assessment_slots=assess,physical_replication_slots=rep,
                         repeat_reference_slots=repeat,donor_slots=0,
                         unique_specimens=cap-repeat,treatment_units_upper=fit+cal+assess,
                         embedded_references_booked=3*(cap-repeat)+repeat))
    for cap,(fit,cal,assess,repeat) in F3.items():
        rows.append(dict(branch="F3",budget=cap,fit_or_pilot_slots=fit-2,calibration_slots=cal,
                         assessment_slots=assess,physical_replication_slots=2,repeat_reference_slots=repeat,
                         donor_slots=0,unique_specimens=cap-repeat,treatment_units_upper=fit-2+cal+assess//2,
                         embedded_references_booked=3*(cap-repeat)+repeat))
    for cap,(donor,pilot,rep,assess,repeat) in F4.items():
        rows.append(dict(branch="F4",budget=cap,fit_or_pilot_slots=pilot,calibration_slots=0,
                         assessment_slots=assess,physical_replication_slots=rep,
                         repeat_reference_slots=repeat,donor_slots=donor,unique_specimens=cap-repeat,
                         treatment_units_upper=pilot+donor//3,
                         embedded_references_booked=3*(cap-repeat)+repeat))
    return pd.DataFrame(rows)


def slot_rows(context, role, start, cells, report_lag=0., release=True):
    rows=[]
    for start_day,row in zip(np.broadcast_to(start,(len(cells),)),cells.itertuples()):
        ready=start_day+row.duration+report_lag if release else np.nan
        rows.append(dict(**context,role=role,specimen=row.specimen,condition=row.condition,
                         start_day=start_day,release_day=ready,physical_specimen_slot=True))
    return rows


def repeat_rows(context,frame,count):
    # These are separately budgeted repeats on already enrolled cells, with no fabricated observations.
    return [dict(**context,role="repeated_reference",specimen=row.specimen,condition=row.condition,
                 start_day=np.nan,release_day=np.nan,physical_specimen_slot=False)
            for row in frame.iloc[:count].itertuples()]


def chronological_inventory(kit,stro):
    dates=[]
    for domain,tab,first,last,resolution in (
        ("kit",kit.reset_index(drop=True),pd.to_datetime(kit.cutoff_s,unit="s",utc=True).reset_index(drop=True),
         pd.to_datetime(kit.followup_s,unit="s",utc=True).reset_index(drop=True),"seconds"),
        ("stroebl_calendar",stro.reset_index(drop=True),stro.origin_date.reset_index(drop=True),
         stro.followup_date.reset_index(drop=True)+pd.Timedelta(days=1),"date; outcome usable next day")):
        for i,row in tab.iterrows():
            earlier=tab.loc[last.le(first.iloc[i])&tab.condition.ne(row.condition)&tab[Y].notna()]
            dates.append(dict(dataset=domain,specimen=row.specimen,condition=row.condition,
                              issue=first.iloc[i],resolution=resolution,
                              prior_cells_other_conditions=len(earlier),
                              prior_conditions=earlier.condition.nunique()))
    return pd.DataFrame(dates)
