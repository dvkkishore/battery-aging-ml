"""C05B. Independent Klick landmark forecasts and endpoint availability."""

import re

import numpy as np
import pandas as pd

from Implementation.Limited_Data_Evaluation.common import MODELS, REF, Y, interval, labeled, model_fit, point, predict, prediction_frame


DAY = 86400
# Klick et al., Table 2. Throughput is available in the paper, but event timestamps are not.
CID = set("""
S2000FP5HX S2000FNILQ S2000FQ9MI S2000FMK8H S2000FMUJX S2000FNA0F
S2000FLYO2 S2000FMG4P S2000FN3JX S2000FOCH9 S2000FN8BU S2000FONCM
S2000FO405 S2000FNG5F S2000FOQ09 S2000FQ6K4 S2000FOSGS S2000FQ87T S2000FPFHG S2000FPM7N
""".split())
# Landmark age, origin tolerance, extra horizon, outcome tolerance, confirmation delay in days.
CONTRACTS = {"cycling": (28, 10, 30, 12, 0), "room_temperature": (28, 10, 30, 12, 5 / 24),
             "calendar": (157, 4, 132, 4, 0)}
DESIGN = ("nominal_temp_c", "dod_pct", "charge_rate_c", "discharge_rate_c")
CHAMBER = re.compile(r"DOD(\d+)_([\d.]+)C([\d.]+)C_(-?\d+)degC")


def build(workspace):
    root = workspace / "Data/Validation"
    records = pd.concat([pd.read_csv(root / n) for n in ("klick_reference.csv", "klick_rt_reference.csv")])
    archive_roster = set(records.specimen)
    if not CID <= archive_roster:
        raise ValueError(f"Unmatched reported CID IDs: {sorted(CID - archive_roster)}")
    data = []
    for (mode, group, specimen), frame in records.groupby(["mode", "condition", "specimen"]):
        complete = frame.loc[frame.status.eq("usable")].copy()
        complete["end"] = pd.to_datetime(complete.discharge_end_local, format="mixed")
        complete = complete.sort_values(["end", "member"])
        baseline = complete.loc[complete.visit_code.eq(0)]
        if len(baseline) != 1:
            raise ValueError(f"Invalid baseline for {specimen}")
        base = baseline.iloc[0]
        complete["days"] = (complete["end"] - base["end"]).dt.total_seconds() / DAY
        landmark, window, horizon, tolerance, confirmation = CONTRACTS[mode]
        baseline_window = complete.days.between(50, 70)
        candidate = complete.loc[complete.days.gt(0) & complete.days.between(landmark - window, landmark + window)]
        schedule = ""
        if mode == "calendar":
            schedule = "-".join(complete.visit_code.astype(int).astype(str))
        if mode == "room_temperature" and group == "DOD100_1C1C_RT":
            schedule = "testname_1C1C" if base.member.split("/")[-1].endswith("_1C1C.ird") else "other_testname"
        condition = group + (f"/{schedule}" if schedule else "")
        row = {
            "specimen": specimen, "mode": mode, "condition": condition, "nominal_group": group,
            "schedule": schedule, "baseline_ah": base.discharge_Ah, "origin_age_days": np.nan,
            "origin_retention_pp": np.nan, Y: np.nan, "followup_age_days": np.nan,
            "actual_horizon_days": np.nan, "last_reference_age_days": complete.days.max(),
            "cid_documented": specimen in CID,
            "cid_status": ("documented_chamber_CID" if specimen in CID else
                           "RT_no_complete_ID_ledger" if mode == "room_temperature" else "not_documented"),
            "landmark_eligible": not candidate.empty, "baseline_day60_available": bool(baseline_window.any()),
            "baseline_member": base.member, "origin_member": "", "followup_member": "",
            "endpoint_status": "no_origin_in_window", "extra_confirmation_days": confirmation,
        }
        factors = CHAMBER.fullmatch(group)
        if factors:
            d, chg, dis, t = map(float, factors.groups())
            row.update(dod_pct=d, charge_rate_c=chg, discharge_rate_c=dis, nominal_temp_c=t)
        if not candidate.empty:
            origin = candidate.iloc[0]
            issue = origin.days + confirmation
            row.update(origin_age_days=issue, origin_retention_pp=100 * origin.discharge_Ah / base.discharge_Ah,
                       origin_member=origin.member, endpoint_status="unobserved_followup")
            delta = complete.days - issue
            compatible = complete.loc[delta.gt(0) & delta.sub(horizon).abs().le(tolerance)].copy()
            if not compatible.empty:
                compatible["distance"] = (compatible.days - issue - horizon).abs()
                selected = compatible.sort_values(["distance", "end"]).iloc[0]
                row.update({Y: 100 * selected.discharge_Ah / base.discharge_Ah,
                            "followup_member": selected.member, "endpoint_status": "observed",
                            "followup_age_days": selected.days, "actual_horizon_days": selected.days - issue})
        data.append(row)
    return pd.DataFrame(data).set_index("specimen")


def run(workspace, out):
    data = build(workspace)
    data.to_csv(out / "b_klick_eligibility.csv")
    predictions, manifests = [], []
    for mode, family in data.groupby("mode"):
        eligible = family.loc[family.landmark_eligible]
        observed = labeled(eligible)
        use_models = len(observed) >= 20 and observed.condition.nunique() >= 6
        for condition, test in eligible.groupby("condition"):
            train = observed.loc[observed.condition.ne(condition)]
            policies = MODELS if use_models and len(train) >= 15 and train.condition.nunique() >= 5 else MODELS[:1]
            manifests.extend({"protocol": mode, "held_condition": condition, "role": role,
                              "specimen": cell, "condition": row.condition}
                             for role, frame in (("assessment", test), ("proper_fit", train if use_models else train.iloc[:0]))
                             for cell, row in frame.iterrows())
            for name in policies:
                estimator = model_fit(name, train, REF + DESIGN if name == "gaussian_process" else REF)
                y, sd = predict(name, estimator, test)
                predictions.append(prediction_frame(test, y, sd, np.inf, protocol=mode, model=name,
                                                    proper_fit_cells=len(train) if name != "persistence" else 0))
    pd.DataFrame(manifests).to_csv(out / "b_split_manifest.csv", index=False)
    scores = pd.concat(predictions, ignore_index=True)
    scores.to_csv(out / "b_predictions.csv", index=False)
    table = []
    for (mode, model), group in scores.groupby(["protocol", "model"]):
        family = data.loc[data["mode"].eq(mode)]
        measured = group.loc[group.actual_pp.notna()]
        condition_mae = (measured.prediction_pp - measured.actual_pp).abs().groupby(measured.condition).mean()
        table.append({
            "protocol": mode, "model": model, "archive_specimens": len(family),
            "origin_eligible": int(family.landmark_eligible.sum()), "forecast_rows": len(group),
            "unobserved_among_forecast": int(group.actual_pp.isna().sum()),
            "condition_groups_scored": measured.condition.nunique(), "macro_condition_mae_pp": condition_mae.mean(),
            "documented_cid_archive": int(family.cid_documented.sum()),
            "documented_cid_origin_eligible": int(family.loc[family.landmark_eligible, "cid_documented"].sum()),
            "documented_cid_no_origin": int(family.loc[~family.landmark_eligible, "cid_documented"].sum()),
            "documented_cid_no_followup": int(family.loc[family.endpoint_status.eq("unobserved_followup"),
                                                         "cid_documented"].sum()),
            **point(group.actual_pp, group.prediction_pp),
            **{f"native_{k}": v for k, v in interval(group.actual_pp, group.gp_lower_pp, group.gp_upper_pp).items()},
        })
    pd.DataFrame(table).to_csv(out / "b_by_protocol.csv", index=False)
