"""Prepare finite replay pools from the pinned C02 and C03 receipts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
KIT_HASH = "5bb11e1a1d3eb5d8a13585bf32a9cfefcf34b94a488b5e0727994861f98d272e"
FACTORS = ["nominal_temp_c", "charge_rate_c", "discharge_rate_c", "aging_v_min", "aging_v_max"]
DAY = 86400
SEED = 20261216
PLANNED_DAYS = 28


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_kit(workspace):
    folder = workspace / "Data/Preprocessing/Early_Aging_Forecasting"
    provenance = json.loads((folder / "preparation.json").read_text(encoding="utf-8"))
    if (provenance["archive_sha256"] != KIT_HASH or provenance["horizon_days"] != 21
            or provenance["origin_nominal_days"] != 7 or provenance["followup_tolerance_days"] != 3):
        raise ValueError("Unexpected C03 endpoint or source release")
    all_cells = pd.read_csv(folder / "eligibility.csv")
    cells = all_cells.loc[all_cells.age_mode.eq("cycle")].copy()
    if cells.specimen.duplicated().any() or len(cells) != 144:
        raise ValueError("Unexpected KIT cycling inventory")
    if not cells.groupby("condition")[FACTORS].nunique().eq(1).all().all():
        raise ValueError("Nominal factors vary within a KIT condition")
    cells["comparable"] = (
        cells.status.eq("scored") & np.isfinite(cells.target_retention_pp)
        & cells.followup_checkup.eq(2) & cells.followup_days.between(18, 24)
        & cells.followup_s.gt(cells.cutoff_s) & cells.cutoff_s.gt(cells.baseline_s)
    )
    cells["release_age_days"] = (cells.followup_s - cells.baseline_s) / DAY
    counts = cells.groupby("condition").comparable.agg(["size", "sum"])
    if len(counts) != 48 or not counts["size"].eq(3).all():
        raise ValueError("Expected the audited nominal KIT triplicates")
    cells["complete_triplicate"] = cells.condition.map(counts["sum"].eq(3))
    return cells.sort_values(["condition", "specimen"])


def prepare_klick(workspace):
    folder = workspace / "Data/Validation"
    parts = [pd.read_csv(folder / name) for name in ("klick_reference.csv", "klick_rt_reference.csv")]
    data = pd.concat(parts, ignore_index=True)
    records = []
    for (mode, condition, specimen), group in data.groupby(["mode", "condition", "specimen"]):
        good = group.loc[group.status.eq("usable")].copy()
        good["end"] = pd.to_datetime(good.discharge_end_local, format="mixed")
        base = good.loc[good.visit_code.eq(0)]
        if len(base) != 1:
            raise ValueError(f"{specimen}: expected exactly one screened baseline")
        days = (good["end"] - base["end"].iloc[0]).dt.total_seconds() / DAY
        # Calendar schedules are identified by their actual visit-code sequence.
        schedule = ""
        if mode == "calendar":
            schedule = "-".join(good.sort_values("end").visit_code.astype(int).astype(str))
        if mode == "room_temperature" and condition == "DOD100_1C1C_RT":
            source = Path(base.member.iloc[0]).stem
            schedule = "testname_1C1C" if source.endswith("_1C1C") else "other_testname"
        for horizon, tolerance in ([(289, 3)] if mode == "calendar" else [(30, 7), (60, 10), (90, 14)]):
            eligible = good.assign(days=days, distance=days.sub(horizon).abs())
            choices = eligible.loc[eligible.distance.le(tolerance)].sort_values(["distance", "end", "member"])
            record = {
                "mode": mode, "condition": condition, "schedule": schedule, "specimen": specimen,
                "temperature": condition.split("_")[-1], "horizon_days": horizon, "tolerance_days": tolerance,
                "comparable": not choices.empty, "baseline_member": base.member.iloc[0],
                "followup_member": "", "matched_days": np.nan, "retention_pp": np.nan,
            }
            if not choices.empty:
                row = choices.iloc[0]
                record.update(followup_member=row.member, matched_days=row.days,
                              retention_pp=100 * row.discharge_Ah / base.discharge_Ah.iloc[0])
            records.append(record)
    return pd.DataFrame(records)


def pool_counts(klick):
    groups = ["mode", "condition", "schedule", "temperature", "horizon_days", "tolerance_days"]
    counts = klick.groupby(groups, dropna=False).comparable.agg(nominal="size", comparable="sum").reset_index()
    counts["optional_after_two_pilots_and_reserve"] = (counts.comparable - 3).clip(lower=0)
    counts["optional_after_one_pilot_and_reserve"] = (counts.comparable - 2).clip(lower=0)
    return counts


def build(workspace, out):
    kit = prepare_kit(workspace)
    klick = prepare_klick(workspace)
    kit.to_csv(out / "kit_pool.csv", index=False)
    klick.to_csv(out / "klick_pool.csv", index=False)
    pool_counts(klick).to_csv(out / "klick_pool_counts.csv", index=False)
    paths = [
        "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv", "Data/Preprocessing/Early_Aging_Forecasting/preparation.json",
        "Data/Validation/klick_reference.csv", "Data/Validation/klick_rt_reference.csv",
    ]
    (out / "source_hashes.json").write_text(json.dumps({s: digest(workspace / s) for s in paths}, indent=2) + "\n",
                                          encoding="utf-8")
    return kit, klick
