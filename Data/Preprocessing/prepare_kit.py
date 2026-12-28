"""Build the day-7 KIT forecast cohort and a record of every screened specimen."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Data.Validation.load_datasets import iter_kit, kit_payload, kit_reference, kit_stops


KIT_SHA256 = "5bb11e1a1d3eb5d8a13585bf32a9cfefcf34b94a488b5e0727994861f98d272e"
DAY = 86400
ORIGIN_DAY = 7
ORIGIN_TOLERANCE = 2
HORIZON = 21
FOLLOWUP_TOLERANCE = 3
FIRST_MANUAL_INDEX = 28
MODES = {1: "calendar", 2: "cycle", 3: "profile"}
SETTINGS = {
    "age_temp": "nominal_temp_c", "age_soc": "storage_soc_pct",
    "age_chg_rate": "charge_rate_c", "age_dischg_rate": "discharge_rate_c",
    "age_profile": "profile_code", "V_min_cyc_V": "aging_v_min", "V_max_cyc_V": "aging_v_max",
}
REFERENCE_INPUTS = ["baseline_ah", "origin_age_days", "origin_retention_pp"]
EXPOSURE_INPUTS = ["log1p_operating_discharge_ah", "operating_temp_offset_c"]
FEATURE_SETS = {
    "reference": (REFERENCE_INPUTS, []),
    "conditions_exposure": (
        REFERENCE_INPUTS + [name for name in SETTINGS.values() if name != "profile_code"] + EXPOSURE_INPUTS,
        ["age_mode", "profile_code"],
    ),
}


def comparable_refs(table):
    refs = kit_reference(table)
    refs = refs.loc[
        np.isfinite(refs.timestamp_s) & np.isfinite(refs.delta_q_dischg_Ah)
        & refs.delta_q_dischg_Ah.lt(0) & refs.num_cycles_checkup.ge(0)
    ]
    return refs.sort_values("timestamp_s", kind="stable")


def prefix_features(table, baseline, origin, nominal_temp):
    """Reduce completed segment records and the snapshots present at the two RPTs."""
    prefix = table.loc[table.timestamp_s.between(baseline.timestamp_s, origin.timestamp_s)]
    op = prefix.loc[
        prefix.cyc_condition.eq(1) & prefix.cyc_duration_s.gt(0)
        & (prefix.timestamp_s - prefix.cyc_duration_s).ge(baseline.timestamp_s)
    ]
    thermal = op.loc[np.isfinite(op.t_start_degC) & np.isfinite(op.t_end_degC)]
    # Endpoints approximate recorded temperature during each completed segment.
    offset = np.nan
    if not thermal.empty:
        midpoint = (thermal.t_start_degC + thermal.t_end_degC) / 2
        offset = np.average(midpoint - nominal_temp, weights=thermal.cyc_duration_s)
    throughput = origin.total_q_dischg_cyc_OT_Ah - baseline.total_q_dischg_cyc_OT_Ah
    return {
        "baseline_ah": -baseline.delta_q_dischg_Ah,
        "origin_age_days": (origin.timestamp_s - baseline.timestamp_s) / DAY,
        "origin_retention_pp": 100 * origin.delta_q_dischg_Ah / baseline.delta_q_dischg_Ah,
        "log1p_operating_discharge_ah": np.log1p(throughput) if throughput >= 0 else np.nan,
        "operating_temp_offset_c": offset, "operating_discharge_ah": throughput,
        "prefix_source_max_s": prefix.timestamp_s.max(), "operating_segment_count": len(op),
        "temperature_segment_count": len(thermal),
    }


def make_example(table, nominal_temp):
    """Select the actual cutoff before evaluating the presence of the later label."""
    refs = comparable_refs(table)
    manual = refs.num_cycles_checkup.ge(FIRST_MANUAL_INDEX)
    visits = refs.loc[~manual]
    audit = {"comparable_nonmanual_visits": len(visits), "manual_visits_excluded": int(manual.sum())}
    baseline = visits.loc[visits.num_cycles_checkup.eq(0)]
    if len(baseline) != 1:
        return {**audit, "status": "baseline_missing_or_ambiguous"}
    baseline = baseline.iloc[0]
    audit.update(baseline_s=baseline.timestamp_s, baseline_row=int(baseline.name))
    origin = visits.loc[
        visits.num_cycles_checkup.eq(1)
        & ((visits.timestamp_s - baseline.timestamp_s) / DAY - ORIGIN_DAY).abs().le(ORIGIN_TOLERANCE)
    ]
    if len(origin) != 1:
        return {**audit, "status": "origin_missing_or_ambiguous"}
    origin = origin.iloc[0]
    audit.update(cutoff_s=origin.timestamp_s, cutoff_row=int(origin.name),
                 **prefix_features(table, baseline, origin, nominal_temp))
    elapsed = (visits.timestamp_s - origin.timestamp_s) / DAY
    deviation = (elapsed - HORIZON).abs()
    window = deviation.loc[elapsed.gt(0) & deviation.le(FOLLOWUP_TOLERANCE)]
    if window.empty:
        return {**audit, "status": "no_comparable_followup_in_window"}
    # Visits were stably sorted by time, so equal deviations favor the earlier visit.
    row = window.idxmin()
    followup = visits.loc[row]
    return {
        **audit, "status": "scored", "followup_s": followup.timestamp_s, "followup_row": int(row),
        "followup_checkup": int(followup.num_cycles_checkup), "followup_days": elapsed.loc[row],
        "followup_ah": -followup.delta_q_dischg_Ah,
        "target_retention_pp": 100 * followup.delta_q_dischg_Ah / baseline.delta_q_dischg_Ah,
    }


def prepare(source, out):
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != KIT_SHA256:
        raise ValueError(f"{source}: expected the C02 KIT processed archive SHA-256, got {digest}")
    records = []
    with kit_payload(source) as payload:
        configuration = {}
        auxiliary = []
        for meta, table in iter_kit(payload, "cfg"):
            member, cell, group, replicate, board, channel = meta
            if cell is None:
                auxiliary.append(member)
                continue
            if len(table) != 1 or cell in configuration:
                raise ValueError(f"Unexpected primary configuration: {member}")
            row = table.iloc[0]
            config = {output: row[field] for field, output in SETTINGS.items()}
            config["profile_code"] = str(int(config["profile_code"]))
            configuration[cell] = ((board, channel), {
                **config, "cfg_member": member, "condition": f"P{group:03}", "replicate": replicate,
                "age_mode": MODES[int(row.age_type)],
            })
        stops = kit_stops(payload)
        seen = set()
        for meta, table in iter_kit(payload, "eoc"):
            member, cell, _, _, board, channel = meta
            if cell is None:
                continue
            location, config = configuration[cell]
            if cell in seen or location != (board, channel):
                raise ValueError(f"Inconsistent primary EOC identity: {member}")
            seen.add(cell)
            result = make_example(table, config["nominal_temp_c"])
            stop = stops[location]  # Retrospective diagnosis only. Never used as a model input.
            records.append({
                "specimen": cell, **config, "board": board, "channel": channel, "eoc_member": member,
                **result, "publisher_stop_reason": stop["status"], "publisher_stop_date": stop["date"],
            })
    if len(seen) != 228 or seen != set(configuration):
        raise ValueError("Primary specimen inventory differs from C02")
    eligibility = pd.DataFrame(records).sort_values("specimen")
    out.mkdir(parents=True, exist_ok=True)
    eligibility.to_csv(out / "eligibility.csv", index=False)
    eligibility.loc[eligibility.status.eq("scored")].to_csv(out / "examples.csv", index=False)
    provenance = {
        "archive_sha256": digest, "primary_specimens": len(eligibility), "auxiliary_cfg_members": auxiliary,
        "status_counts": eligibility.status.value_counts().to_dict(),
        "origin_nominal_days": ORIGIN_DAY, "origin_tolerance_days": ORIGIN_TOLERANCE,
        "horizon_days": HORIZON, "followup_tolerance_days": FOLLOWUP_TOLERANCE,
        "first_excluded_manual_index": FIRST_MANUAL_INDEX, "model_feature_columns": FEATURE_SETS,
    }
    (out / "preparation.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(eligibility.groupby(["age_mode", "status"]).size().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.out)
