"""Reconstruct issue-time discharge shapes from approved C06C reference files."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT
DATASETS = ("stroebl_calendar", "bahrke_calendar", "isu_short", "isu_weekly")
GRID = np.r_[0., np.linspace(.08, .92, 12), 1.]
SHAPE = [f"v_{i:02}" for i in range(len(GRID))]
ROLES = ("baseline", "origin")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def elapsed(series):
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds().to_numpy()


def cc_shape(seconds, amps, volts, expected, max_gap=60):
    """Interpolate within the observed CC discharge phase in normalized passed charge."""
    t, i, v = map(lambda x: np.asarray(x, dtype=float), (seconds, amps, volts))
    dt = np.diff(t)
    if (len(t) < 20 or not np.isfinite(np.r_[t,i,v]).all() or np.any(dt <= 0)
            or np.any(dt > max_gap) or abs(np.median(i)+expected) > .1*expected
            or np.any(i > .03) or v[0]-v[-1] < .6):
        return None
    charge = np.r_[0, np.cumsum(dt * np.maximum(0,-(i[:-1]+i[1:])/2))]/3600
    unique = np.r_[True, np.diff(charge)>0]
    return np.interp(GRID, charge[unique]/charge[-1], v[unique]), charge[-1]


def st_wave(archive, member):
    frame = pd.read_csv(archive.open(member), usecols=["step_type","run_time","c_cur","c_vol","c_surf_temp"])
    seg = frame.loc[frame.step_type.eq(22)]
    if seg.empty or not np.all(np.diff(seg.index)==1):
        return None
    result = cc_shape(elapsed(seg.run_time),seg.c_cur,seg.c_vol,4.9)
    if result is None:
        return None
    return (*result, float(seg.c_surf_temp.median()), int(seg.index[0]), int(seg.index[-1]))


def ba_wave(path, ref):
    with path.open(encoding="latin1") as source:
        header = next(i for i,line in enumerate(source) if line.startswith("~Time[h]\t"))
    fields = ["~Time[h]","U[V]","I[A]","Command","Line","T1[°C]"]
    frame = pd.read_csv(path, encoding="latin1", sep="\t", skiprows=header, usecols=fields)
    # Find the one audited CC leg that feeds the relevant CV leg and ends at the audited time.
    groups = list(frame.groupby(frame.Line.ne(frame.Line.shift()).cumsum(), sort=False))
    ready_hours = (pd.Timestamp(ref.ready)-pd.Timestamp(ref.test_start)).total_seconds()/3600
    for (_,cc),(_,cv) in zip(groups,groups[1:]):
        if (cc.Line.iat[0] == ref.cc_line and cv.Line.iat[0] == ref.cv_line
                and abs(cv["~Time[h]"].iat[-1]-ready_hours)<1e-5 and cc.Command.eq("Discharge").all()):
            shape = cc_shape(cc["~Time[h]"]*3600,cc["I[A]"],cc["U[V]"],.625)
            if shape is not None:
                return (*shape, float(cc["T1[°C]"].median()), int(cc.index[0]), int(cc.index[-1]))
    return None


def isu_wave(q, capacity):
    q = np.asarray(q,dtype=float)
    if q.shape != (1000,) or not np.isfinite(q).all() or abs(q[0]-capacity)>.002:
        return None
    q = q[::-1]
    if q[-1]-q[0] <= .1 or (np.maximum.accumulate(q)-q).max() > .02*(q[-1]-q[0]):
        return None
    q = np.maximum.accumulate(q)
    # Use the measured 3.00–4.18 V support. Do not extrapolate the curve or infer time/current.
    unique = np.r_[True,np.diff(q)>0]
    v = np.linspace(4.18,3.,1000)
    return np.interp(GRID, (q[unique]-q[0])/(q[-1]-q[0]), v[unique]), q[-1]-q[0], np.nan, 0, 999


def cycle_scout(data,out):
    outcomes, tensors, specimen_ids = [], [], []
    for path in sorted((data/"stroebl").glob("*z25*.zip")):
        with ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.endswith("_ZYK.csv")]
            ref = [n for n in archive.namelist() if n.endswith(("_CU.csv","_exCU.csv"))]
            member = sorted(members)[0]
            f = pd.read_csv(archive.open(member),usecols=["step_type","run_time","c_cur","c_vol","c_surf_temp"])
            blocks = [g for _,g in f.groupby(f.step_type.ne(f.step_type.shift()).cumsum(),sort=False)]
            paired = []
            for a,b in zip(blocks,blocks[1:]):
                if (a.step_type.iat[0],b.step_type.iat[0]) != (41,42):
                    continue
                if len(a)<20 or len(b)<20:
                    continue
                t = elapsed(pd.concat([a,b]).run_time)
                if not np.isfinite(t).all() or not (np.diff(t)>0).all():
                    continue
                paired.append((a,b,t))
            samples = paired[:100]
            charge_ah,discharge_ah,depth,positive_gap = [],[],[],[]
            prefix=[]
            for a,b,t in samples:
                aa = np.trapezoid(a.c_cur,t[:len(a)])/3600
                bb = np.trapezoid(-b.c_cur,t[len(a):])/3600
                if aa>0 and bb>0:
                    charge_ah.append(aa)
                    discharge_ah.append(bb)
                    depth.append(bb/4.9)
                    positive_gap.append(t[len(a)]-t[len(a)-1])
                    phase_data=[]
                    for part,seconds in ((a,t[:len(a)]),(b,t[len(a):])):
                        volts,amps=part.c_vol.to_numpy(),part.c_cur.to_numpy()
                        passed=np.r_[0,np.cumsum(np.diff(seconds)*np.abs((amps[:-1]+amps[1:])/2))]/3600
                        grid=np.linspace(seconds[0],seconds[-1],50)
                        phase_data.append(np.stack([np.interp(grid,seconds,values) for values in (volts,amps,passed)],axis=-1))
                    prefix.append(phase_data)
            # Rest is a distinct logged zero-current phase, rather than a gap between active phases.
            rest_blocks = sum(g.step_type.iat[0] not in (0,41,42) and g.c_cur.abs().median()<.01 for g in blocks)
            entry=next(n for n in archive.namelist() if n.endswith("_ET_T23.csv"))
            base=st_wave(archive,entry)
            comparable=[st_wave(archive,n) for n in sorted(ref)]
            retention=np.array([100*r[1]/base[1] for r in comparable if r is not None]) if base else np.array([])
            if len(prefix)==100:
                tensors.append(prefix)
                specimen_ids.append(member.split("/")[0])
            outcomes.append(dict(archive=path.name,specimen=member.split("/")[0],first_member=member,
                cycling_files=len(members),reference_files=len(ref),first_file_complete_pairs=len(paired),
                candidate_early_pairs=len(charge_ah),max_boundary_gap_s=max(positive_gap,default=np.nan),
                median_apparent_ce=np.median(np.array(discharge_ah)/np.array(charge_ah)),
                median_nominal_discharge_fraction=np.median(depth),logged_rest_blocks=rest_blocks,
                comparable_reference_count=len(retention), minimum_reference_retention_pp=min(retention,default=np.nan),
                last_reference_retention_pp=retention[-1] if len(retention) else np.nan,
                reference_80pct_crossings=int((retention<=80).sum()),
                surface_available=f.c_surf_temp.notna().mean(),
                first_cycle_voltage_samples=len(samples[0][0])+len(samples[0][1]) if samples else 0))
    np.savez_compressed(out/"cycle_input_scout.npz",values=np.asarray(tensors),specimen=specimen_ids,
                        features=["voltage_v","current_a","phase_passed_ah"],phases=["charge","discharge"])
    return pd.DataFrame(outcomes)


def receipt_path(workspace, name):
    directory, filename = name.split("/", 1)
    base = "Data/Preprocessing/External_Validation" if directory == "prepared" else "Results/Tables/External_Validation"
    return workspace / base / filename


def run(prior, out):
    out.mkdir(parents=True,exist_ok=True)
    data = prior/"Data/Acquisition/raw"
    eligible = pd.read_csv(prior/"Data/Preprocessing/External_Validation/external_eligibility.csv")
    issued = eligible.loc[eligible.dataset.isin(DATASETS)&eligible.origin_retention_pp.notna()]
    ba = pd.read_csv(prior/"Data/Preprocessing/External_Validation/bahrke_references.csv").set_index("member")
    rows = []
    with ZipFile(next((data/"isu").glob("*Q_interpolated.zip"))) as q:
        by_cell = {Path(n).stem:n for n in q.namelist() if n.endswith(".csv")}
        for r in issued.itertuples():
            if r.dataset.startswith("isu"):
                name = by_cell.get(r.specimen)
                curve = pd.read_csv(q.open(name),header=None,usecols=[0,1]).to_numpy() if name else None
            for visit in ROLES:
                member = getattr(r,f"{visit}_member")
                if r.dataset=="stroebl_calendar":
                    with ZipFile(data/"stroebl"/r.archive) as z:
                        w = st_wave(z,member)
                elif r.dataset=="bahrke_calendar":
                    w = ba_wave(data/"bahrke"/member,ba.loc[member])
                else:
                    issue = visit=="origin"
                    capacity = r.baseline_ah*(r.origin_retention_pp/100 if issue else 1.)
                    w = isu_wave(curve[:,int(issue)],capacity) if curve is not None else None
                    member = f"{name}#col{int(issue)}"
                row = dict(dataset=r.dataset,specimen=r.specimen, condition=r.condition,visit=visit,
                           member=member,source_archive=r.archive if r.dataset=="stroebl_calendar" else
                           "Q_interpolated.zip" if r.dataset.startswith("isu") else "",
                           usable=w is not None,capacity_in_window_ah=np.nan,surface_c=np.nan,
                           source_start=np.nan,source_end=np.nan)
                if w is not None:
                    row.update(zip(SHAPE,w[0]))
                    row.update(capacity_in_window_ah=w[1],surface_c=w[2],source_start=w[3],source_end=w[4])
                rows.append(row)
    shapes = pd.DataFrame(rows)
    if shapes.duplicated(["dataset","specimen","visit"]).any():
        raise ValueError("Duplicate shape lineage")
    shapes.to_csv(out/"shapes.csv", index=False)
    cycle_scout(data,out).to_csv(out/"cycle_gate.csv",index=False)
    receipts = {name:sha(receipt_path(prior, name)) for name in (
        "prepared/external_eligibility.csv","prepared/bahrke_references.csv",
        "prepared/source_receipts.json","results/split_manifest.csv","results/predictions.csv.gz")}
    (out/"lineage.json").write_text(json.dumps(receipts,indent=2)+"\n",encoding="utf-8")
    print(shapes.groupby(["dataset","visit"]).usable.agg(["sum","count"]).to_string(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior",type=Path,default=PRIOR)
    cli.add_argument("--out",type=Path,default=ROOT / ".replay/Waveform_Features/prepared")
    args=cli.parse_args()
    run(args.prior,args.out)
