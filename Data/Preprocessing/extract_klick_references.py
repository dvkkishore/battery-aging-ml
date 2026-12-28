"""Verify C/2 discharges in dedicated and embedded Klick reference tests."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import pandas as pd

from Data.Validation.load_datasets import klick_archive, klick_ird_header, klick_members, read_klick_member
from Data.Validation.validate_datasets import stats


STEP_COLUMNS = ["Time", "Current", "Voltage", "Ah_counter", "StepID"]


def reference_steps(archive, member, step):
    """Split repeated occurrences of the same exported step, including across chunks."""
    parts = []
    for data in read_klick_member(archive, member):
        picked = data.loc[data.StepID.eq(step), ["Time", "Current", "Voltage", "Ah_counter"]]
        if not picked.empty:
            parts.append(picked)
    if parts:
        rows = pd.concat(parts)
        runs = rows.index.to_series().diff().ne(1).cumsum()
        yield from (group for _, group in rows.groupby(runs, sort=False))


def embedded_reference_steps(archive, member):
    """Match the Neware reference discharge followed five exported steps later by qOCV."""
    discharges = []
    qocv_start = {}
    for data in read_klick_member(archive, member, chunksize=750_000, usecols=STEP_COLUMNS):
        baseline_current = data.Current.between(-0.63, -0.57)
        discharges.append(data.loc[baseline_current, STEP_COLUMNS])
        slow = data.loc[data.Current.between(-0.063, -0.057), ["StepID", "Time"]]
        for step, time in slow.groupby("StepID", sort=False).Time.first().items():
            qocv_start.setdefault(step, time)
    if not discharges:
        return
    rows = pd.concat(discharges)
    runs = (rows.index.to_series().diff().ne(1) | rows.StepID.ne(rows.StepID.shift())).cumsum()
    for _, segment in rows.groupby(runs, sort=False):
        step = int(segment.StepID.iloc[0])
        delay_hours = qocv_start.get(step + 5, float("inf")) - segment.Time.iloc[-1]
        if step == 8 or 1 <= delay_hours <= 5:
            yield step, segment


def reference_capacity(rows):
    """Screen a single occurrence against the expected current, voltage and Ah."""
    row0, row1 = rows.iloc[0], rows.iloc[-1]
    unit = "h" if pd.api.types.is_numeric_dtype(rows.Time) else None
    start = pd.to_timedelta(row0.Time, unit=unit)
    end = pd.to_timedelta(row1.Time, unit=unit)
    duration = (end - start).total_seconds() / 3600
    median_i = float(rows.Current.median())
    capacity = float(row0.Ah_counter - row1.Ah_counter)
    if not (-0.63 <= median_i <= -0.57 and row0.Voltage >= 3.5 and row1.Voltage <= 1.52
            and duration > 0 and capacity > 0):
        return "incomplete or nonmatching C/2 discharge", {}
    return "usable", {
        "discharge_Ah": capacity, "duration_h": duration, "median_current_A": median_i,
        "start_voltage_V": float(row0.Voltage), "end_voltage_V": float(row1.Voltage),
        "source_row_start": int(rows.index[0]), "source_row_end": int(rows.index[-1]),
        "file_offset_end": str(row1.Time), "elapsed_at_discharge_end": end,
    }


def reference_records(path, phase):
    with klick_archive(path) as archive:
        for member, serial in klick_members(archive):
            parts = PurePosixPath(member.filename).parts
            if not serial or PurePosixPath(member.filename).suffix.lower() != ".ird":
                continue
            embedded = len(parts) == 2 and parts[0].endswith("_RT")
            dedicated = len(parts) == 3 and parts[1] == "CU_at_25degC"
            if not (embedded or dedicated):
                continue
            if (embedded and phase == "dedicated") or (dedicated and phase == "room_temperature"):
                continue
            mode = "room_temperature" if embedded else "calendar" if parts[0].startswith("SOC") else "cycling"
            step = {"room_temperature": 8, "calendar": 6, "cycling": 12}[mode]
            _, header = klick_ird_header(archive, member)
            version = re.search(r"(?:_V|_CU)(\d{2})(?:_|\.ird$)", parts[-1])
            run = {
                "specimen": serial, "condition": parts[0], "mode": mode, "member": member.filename,
                "file_start_local": header["Starttime"],
            }
            visits = list(embedded_reference_steps(archive, member)) if embedded else [
                (step, rows) for rows in reference_steps(archive, member, step)
            ]
            if not visits:
                yield {**run, "visit_code": int(version[1]) if version else None, "step_id": step,
                       "status": "missing reference step"}
                continue
            if dedicated and len(visits) != 1:
                yield {**run, "visit_code": int(version[1]) if version else None, "step_id": step,
                       "status": "multiple reference step runs"}
                continue
            for occurrence, (step_id, rows) in enumerate(visits):
                status, details = reference_capacity(rows)
                if status == "usable":
                    availability = pd.Timestamp(header["Starttime"]) + details.pop("elapsed_at_discharge_end")
                    details["discharge_end_local"] = availability.isoformat()
                visit = occurrence if embedded else (int(version[1]) if version else None)
                yield {**run, "visit_code": visit, "step_id": step_id, "status": status, **details}


def summarize(records):
    modes = {}
    by_cell = defaultdict(list)
    for row in records:
        state = modes.setdefault(row["mode"], {"status": Counter(), "horizons": Counter(), "gaps_days": []})
        state["status"][row["status"]] += 1
        by_cell[row["specimen"]].append(row)
    for rows in by_cell.values():
        state = modes[rows[0]["mode"]]
        state["horizons"]["cells_with_reference_files"] += 1
        good = sorted((row for row in rows if row["status"] == "usable"), key=lambda row: row["discharge_end_local"])
        if not good:
            continue
        state["horizons"]["cells_with_usable_reference"] += 1
        times = [pd.Timestamp(row["discharge_end_local"]) for row in good]
        state["horizons"]["cells_with_usable_followup"] += int(len(good) > 1)
        state["gaps_days"].extend((b - a).total_seconds() / 86400 for a, b in zip(times, times[1:]))
        if good[0]["visit_code"] != 0:
            continue
        state["horizons"]["cells_with_usable_baseline"] += 1
        state["horizons"]["cells_ever_below_80pct_of_baseline"] += int(
            any(row["discharge_Ah"] < 0.8 * good[0]["discharge_Ah"] for row in good[1:])
        )
        days = [(when - times[0]).total_seconds() / 86400 for when in times[1:]]
        for horizon, tolerance in ((14, 4), (30, 7), (60, 10), (90, 14)):
            state["horizons"][f"baseline_plus_{horizon}d_tol{tolerance}"] += int(
                any(abs(day - horizon) <= tolerance for day in days)
            )
    for state in modes.values():
        state["gaps_days"] = stats(state["gaps_days"])
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="CSV of candidate reference measurements")
    parser.add_argument("--phase", choices=("all", "dedicated", "room_temperature"), default="all")
    args = parser.parse_args()
    rows = list(reference_records(args.archive, args.phase))
    if not rows:
        parser.error("no reference files found")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(args.out.suffix + ".tmp")
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(args.out)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
