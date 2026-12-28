"""Screen native reference measurements and materialize provenance-bearing cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
Y = "target_retention_pp"
REF = ("baseline_ah", "origin_age_days", "origin_retention_pp")
FEATURES = {
    "kit": ("nominal_temp_c", "storage_soc_pct", "charge_rate_c", "discharge_rate_c", "age_mode",
            "profile_code", "aging_v_min", "aging_v_max", "log1p_operating_discharge_ah", "operating_temp_offset_c"),
    "stroebl_calendar": ("nominal_temp_c", "storage_soc_pct", "reference_surface_c"),
    "stroebl_cycle": ("nominal_temp_c", "storage_soc_pct", "charge_rate_c", "discharge_rate_c",
                      "dod_pct", "reference_surface_c"),
    "isu_weekly": ("qv_mid_pp", "qv_high_pp"),
    "isu_short": ("qv_mid_pp", "qv_high_pp"),
    "bahrke_calendar": ("nominal_temp_c", "storage_soc_pct"),
}
ST_PATTERN = re.compile(r"_(\d+)_(ET_T23|CU|exCU)\.csv$")


def verify(root, name):
    receipt = json.loads((root / name / "receipt.json").read_text(encoding="utf-8"))
    total = sum(entry["size"] for entry in receipt["files"])
    if not receipt["files"] or total > receipt["limit_bytes"]:
        raise ValueError(f"{name}: acquisition exceeds its cap or has no files")
    for entry in receipt["files"]:
        path = root / name / (entry["path"] if "path" in entry else f"{entry['id']}_{entry['name']}")
        algorithm = "sha3_512" if "sha3_512" in entry else "md5"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, algorithm).hexdigest()
        if path.stat().st_size != entry["size"] or digest != entry[algorithm]:
            raise ValueError(f"Unverified source {path}")
    return receipt


def reference_capacity(time, current, voltage, *, expected, v_start, v_stop, maximum_gap):
    time, current, voltage = (np.asarray(x, dtype=float) for x in (time, current, voltage))
    if (len(time) < 20 or not all(np.isfinite(array).all() for array in (time, current, voltage))
            or np.any(np.diff(time) <= 0) or np.any(np.diff(time) > maximum_gap)
            or not v_start[0] <= voltage[0] <= v_start[1]
            or not v_stop[0] <= voltage[-1] <= v_stop[1]
            or abs(np.median(current) + expected) > expected * .10
            or np.any(current > .03)):
        return np.nan
    return float(np.trapezoid(-current, time) / 3600)


def metadata(text):
    return dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)


def st_visit(arc, member, identifier):
    info = metadata(arc.read(member[:-4] + "_meta.txt").decode("utf-8-sig"))
    if info["Internal cell serial"] != identifier:
        raise ValueError(f"Inconsistent Stroebl serial in {member}")
    data = pd.read_csv(arc.open(member), usecols=["run_time", "c_cur", "c_vol", "c_surf_temp", "step_type"])
    rows = data.step_type.eq(22).to_numpy().nonzero()[0]
    same = len(rows) and rows[-1] - rows[0] + 1 == len(rows)
    if same:
        part = data.iloc[rows]
        time = pd.to_timedelta(part.run_time, errors="coerce").dt.total_seconds()
        ah = reference_capacity(time, part.c_cur, part.c_vol, expected=4.9, v_start=(3.95, 4.25),
                                v_stop=(2.44, 2.56), maximum_gap=60)
        surface = part.c_surf_temp.mean()
    else:
        ah = surface = np.nan
    date = pd.to_datetime(info["Measurement start date"], format="mixed", dayfirst=True, errors="coerce")
    temp = float(re.search(r"[-+]?\d+(?:\.\d+)?", info["Climate chamber temperature setpoint"]).group())
    return dict(specimen=identifier, member=member, date=date, capacity_ah=ah,
                surface_c=surface, reference_setpoint_c=temp, chamber=info["Climate chamber used"],
                channel=info["Test channel"], visit=int(ST_PATTERN.search(member)[1]),
                procedure=ST_PATTERN.search(member)[2])


def make_example(details, base, origin, future):
    status = "missing_origin" if origin is None or base is None else "missing_followup" if future is None else "scored"
    result = dict(**details, status=status, baseline_ah=np.nan, origin_age_days=np.nan,
                  origin_retention_pp=np.nan, target_retention_pp=np.nan, followup_days=np.nan,
                  baseline_member="", origin_member="", followup_member="")
    if base is not None:
        result.update(baseline_ah=base["capacity_ah"], baseline_member=base["member"])
    if origin is not None and base is not None:
        result.update(origin_age_days=origin["age"]-base["age"],
                      origin_retention_pp=100*origin["capacity_ah"]/base["capacity_ah"],
                      origin_member=origin["member"])
    if status == "scored":
        result.update(target_retention_pp=100*future["capacity_ah"]/base["capacity_ah"],
                      followup_days=future["age"]-origin["age"], followup_member=future["member"])
    return result


def stroebl(data):
    root = data / "stroebl"
    roster = pd.read_csv(next(root.glob("*_experiments_meta.csv"))).set_index(["serial_internal","serial","lab"])
    visits, examples = [], []
    for file in sorted(root.glob("*.zip")):
        with ZipFile(file) as arc:
            names = [name for name in arc.namelist() if ST_PATTERN.search(name)]
            anchors = [n for n in names if n.endswith("_ET_T23.csv")]
            if len(anchors) != 1:
                raise ValueError(f"Unexpected number of 23 C entry tests in {file}")
            meta = metadata(arc.read(anchors[0][:-4]+"_meta.txt").decode("utf-8-sig"))
            identifier = meta["Internal cell serial"]
            position, lab = Path(anchors[0]).parent.name, meta["Laboratory identifier"]
            spec = roster.loc[(identifier, position, lab)]
            if not isinstance(spec, pd.Series):
                raise ValueError(f"Nonunique Stroebl roster/archive identity: {file}")
            current = [st_visit(arc, n, identifier) for n in names if int(ST_PATTERN.search(n)[1]) <= 3]
        current.sort(key=lambda r:r["visit"])
        baseline = next(row for row in current if row["procedure"] == "ET_T23")
        for row in current:
            row["age"] = (row["date"]-baseline["date"]).days
            row["archive"] = file.name
        visits.extend(current)
        key = f"{lab}/{spec.stage}/{identifier}/{position}"
        for row in current:
            row["specimen"] = key
        detail = dict(dataset="stroebl_calendar" if spec.type == "k" else "stroebl_cycle", specimen=key,
                      condition=f"{spec.amb_temp_tp:g}/{spec.soc_max_tp:g}/{spec.dod_tp:g}/{spec.c_ch_tp:g}/{spec.c_dch_tp:g}",
                      block=f"{lab}/{spec.stage}/{baseline['chamber']}", lab=lab, stage=spec.stage,
                      nominal_temp_c=spec.amb_temp_tp, storage_soc_pct=100*spec.soc_max_tp, dod_pct=100*spec.dod_tp,
                      charge_rate_c=spec.c_ch_tp, discharge_rate_c=spec.c_dch_tp, archive=file.name,
                      listed_23c_and_checkup_files=len(names),
                      reference_surface_c=np.nan)
        usable = [row for row in current if np.isfinite(row["capacity_ah"]) and pd.notna(row["age"])
                  and abs(row["reference_setpoint_c"]-23) <= .25]
        # Native early calendar window. The date metadata have day precision.
        origin = next((r for r in usable if r["visit"] == 2 and 20 <= r["age"] <= 65), None)
        future = next((r for r in usable if origin is not None and r["visit"] == 3
                       and 20 <= r["age"]-origin["age"] <= 65), None)
        if spec.type != "k":  # A separate, small cycle archive audit, no elapsed-day model on this group.
            origin = future = None
        if origin is not None:
            detail["reference_surface_c"] = origin["surface_c"]
        row = make_example(detail, baseline if baseline in usable else None, origin, future)
        if spec.type != "k":
            row["status"] = "cycling_archive_audit_only"
        examples.append(row)
    return examples, visits


def isu(data):
    root = data / "isu"
    roster = set(pd.read_csv(next(root.glob("*Valid_cells.csv"))).Cell)
    examples, visits = [], []
    with ZipFile(next(root.glob("*capacity_fade.zip"))) as fa, ZipFile(next(root.glob("*Q_interpolated.zip"))) as qa:
        q_names = {Path(n).stem: n for n in qa.namelist() if n.endswith(".csv")}
        for member in sorted(fa.namelist()):
            if not member.endswith(".csv"):
                continue
            specimen = Path(member).stem
            age_group = re.fullmatch(r"(G\d+)C\d+", specimen)[1]
            raw = pd.read_csv(fa.open(member))
            current = [dict(specimen=specimen, age=7*row.Time, capacity_ah=row.Capacity,
                            member=f"{member}#{i}", visit=i) for i, row in raw.iterrows()
                       if np.isfinite(row.Time) and np.isfinite(row.Capacity) and row.Capacity > 0]
            visits.extend(current)
            baseline = next((r for r in current if r["age"] == 0), None)
            short = int(age_group[1:]) >= 20
            lower, upper = (3.8, 5.2) if short else (5, 10)
            origin = next((r for r in current if r["visit"] == 1 and lower <= r["age"] <= upper), None)
            future = next((r for r in current if origin is not None and r["visit"] == 2
                           and lower <= r["age"]-origin["age"] <= upper), None)
            shape = dict(qv_mid_pp=np.nan, qv_high_pp=np.nan)
            if origin is not None and baseline is not None and specimen in q_names:
                curves = pd.read_csv(qa.open(q_names[specimen]), header=None, usecols=[0, 1]).to_numpy()
                if (curves.shape == (1000, 2) and np.isfinite(curves).all()
                        and np.allclose(curves[0], [baseline["capacity_ah"], origin["capacity_ah"]], atol=.002, rtol=0)):
                    shape = dict(qv_mid_pp=100*(curves[170, 1]-curves[550, 1])/baseline["capacity_ah"],
                                 qv_high_pp=100*(curves[550, 1]-curves[890, 1])/baseline["capacity_ah"])
            detail = dict(dataset="isu_short" if short else "isu_weekly",
                          specimen=specimen, condition=age_group, block=member.split("/")[1],
                          listed_valid=specimen in roster, **shape)
            row = make_example(detail, baseline, origin, future)
            if origin is not None:
                # The publisher reconstructs some elapsed durations using adjacent visits.
                # Issue-time predictors therefore use the known nominal ordinal, not that clock.
                row["origin_age_days"] = 7.0
            if specimen not in roster:
                row.update(status="excluded_by_publisher_roster", target_retention_pp=np.nan)
            examples.append(row)
    return examples, visits


def main(workspace, data, out):
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    from Data.Preprocessing.bahrke_references import prepare_bahrke
    approved = {name: verify(data, name) for name in ("stroebl", "isu", "bahrke")}
    a, ledger_a = stroebl(data)
    b, ledger_b = isu(data)
    c, ledger_c = prepare_bahrke(data)
    for name, entries in (("stroebl_references", ledger_a), ("isu_references", ledger_b), ("bahrke_references", ledger_c)):
        pd.DataFrame(entries).to_csv(out / f"{name}.csv", index=False)
    rows = pd.DataFrame(a+b+c)
    for dataset, group in rows.groupby("dataset"):
        if group.specimen.duplicated().any():
            raise ValueError(f"Repeated physical specimen in {dataset}")
        scored = group[group[Y].notna()]
        summaries.append(dict(dataset=dataset, acquired_specimens=len(group), scored=len(scored),
                              conditions=scored.condition.nunique(), status=group.status.value_counts().to_dict()))
    rows.to_csv(out / "external_eligibility.csv", index=False)
    (out / "audit_counts.json").write_text(json.dumps(summaries, indent=2)+"\n", encoding="utf-8")
    source = workspace / "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv"
    with source.open("rb") as stream:
        approved["kit_eligibility_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "source_receipts.json").write_text(json.dumps(approved, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, default=ROOT)
    cli.add_argument("--data", type=Path, default=ROOT / "Data/Acquisition/raw")
    cli.add_argument("--out", type=Path, default=ROOT / ".replay/External_Validation/prepared")
    args = cli.parse_args()
    main(args.workspace, args.data, args.out)
