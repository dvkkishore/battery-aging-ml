"""C04B. Replay repeat allocation for a fixed, matched KIT contrast panel."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from Implementation.Condition_Selection.replicate_pools import PLANNED_DAYS, SEED, pool_counts


POLICIES = ("balanced", "shrunk_variance")
REPETITIONS = 64
MIN_DONORS = 3
PRIOR_DF = 6
REPEAT_WAVE = 5


def kit_panel(kit):
    settings = kit.groupby("condition").first().sort_index()
    matched = settings.loc[settings.discharge_rate_c.eq(1) & settings.charge_rate_c.isin([.33, 1.67])]
    groups = ["nominal_temp_c", "aging_v_min", "aging_v_max"]
    pairs = []
    for (temperature, lower, upper), pair in matched.groupby(groups):
        low = pair.loc[pair.charge_rate_c.eq(.33)]
        high = pair.loc[pair.charge_rate_c.eq(1.67)]
        if len(low) != 1 or len(high) != 1:
            raise ValueError("The fixed factor grid has an unexpected contrast pairing")
        pairs.append({
            "contrast": f"{low.index[0]}_to_{high.index[0]}", "low_condition": low.index[0],
            "high_condition": high.index[0], "nominal_temp_c": temperature,
            "aging_v_min": lower, "aging_v_max": upper, "discharge_rate_c": 1.0,
            "eligible": bool(pair.complete_triplicate.all()),
            "reason": "complete" if pair.complete_triplicate.all() else "an arm lacks three comparable outcomes",
        })
    panel = pd.DataFrame(pairs)
    fixed = panel.loc[panel.eligible]
    target = set(fixed.low_condition) | set(fixed.high_condition)
    donor = kit.loc[kit.complete_triplicate & ~kit.condition.isin(target)].copy()
    return panel, donor


def historical_variance(donor):
    grouped = donor.groupby(["nominal_temp_c", "condition"]).target_retention_pp.agg(n="count", s2="var")
    grouped["df"] = grouped.n - 1
    grouped["sum_squares"] = grouped.df * grouped.s2
    pooled = grouped.sum_squares.sum() / grouped.df.sum()
    temps = grouped.groupby(level=0).agg(n_donors=("n", "size"), df=("df", "sum"), ss=("sum_squares", "sum"))
    temps["pooled_pp2"] = pooled
    temps["stratum_pp2"] = temps.ss / temps.df
    temps["shrunk_pp2"] = (temps.ss + PRIOR_DF * pooled) / (temps.df + PRIOR_DF)
    if not temps.n_donors.ge(MIN_DONORS).all() or not temps.shrunk_pp2.gt(0).all():
        raise ValueError("KIT temperature prior fails the minimum donor support screen")
    return temps.reset_index()


def repeat_order(policy, rank, panel, variance):
    if policy == "shrunk_variance":
        return sorted(rank, key=lambda group: -variance[group] / 2)
    by_condition = {}
    for row in panel.itertuples(index=False):
        by_condition[row.low_condition] = row.contrast
        by_condition[row.high_condition] = row.contrast
    first, second = [], []
    seen = set()
    for condition in rank:
        contrast = by_condition[condition]
        (second if contrast in seen else first).append(condition)
        seen.add(contrast)
    return first + second


def run_policy(policy, rank, panel, match, variance, replay, n_donors):
    runs, outcomes = [], []
    released = {condition: [] for condition in rank}

    def launch(condition, role, day, wave):
        row = match[condition][role]
        release = day + row.release_age_days
        runs.append({
            "replay": replay, "policy": policy, "sequence": len(runs) + 1, "wave": wave,
            "condition": condition, "specimen": row.specimen, "role": role, "start_day": day,
            "release_day": release, "prior_variance_pp2": variance[condition],
            "marginal_contrast_variance_reduction_pp2": (
                variance[condition] / (2 * len(panel)) if role == "repeat" else np.nan),
            "observed_retention_pp": row.target_retention_pp,
        })
        released[condition].append(row.target_retention_pp)

    def assess(day):
        for pair in panel.itertuples(index=False):
            low, high = pair.low_condition, pair.high_condition
            observed = np.mean(released[high]) - np.mean(released[low])
            reference = match[high]["reserve"].target_retention_pp - match[low]["reserve"].target_retention_pp
            estimate_var = variance[low] / len(released[low]) + variance[high] / len(released[high])
            reference_var = variance[low] + variance[high]
            margin = ndtri(.95) * np.sqrt(estimate_var + reference_var)
            outcomes.append({
                "replay": replay, "policy": policy, "committed_runs": len(runs),
                "planned_channel_days": len(runs) * PLANNED_DAYS, "assessment_day": day,
                "common_reserve_specimens": len(rank), "common_donor_specimens": n_donors,
                "contrast": pair.contrast, "nominal_temp_c": pair.nominal_temp_c,
                "low_n": len(released[low]), "high_n": len(released[high]),
                "estimate_pp": observed, "reserved_contrast_pp": reference, "error_pp": observed - reference,
                "estimated_contrast_variance_pp2": estimate_var, "variance_of_reserved_contrast_pp2": reference_var,
                "predictive_low_pp": observed - margin, "predictive_high_pp": observed + margin,
                "reserved_covered": bool(abs(observed - reference) <= margin),
            })

    for condition in rank:
        launch(condition, "pilot", 0.0, 0)
    day = max(row["release_day"] for row in runs)
    assess(day)
    ordering = repeat_order(policy, rank, panel, variance)
    for offset in range(0, len(rank), REPEAT_WAVE):
        day = float(np.ceil(day))
        for condition in ordering[offset:offset + REPEAT_WAVE]:
            launch(condition, "repeat", day, offset // REPEAT_WAVE + 1)
        day = max(row["release_day"] for row in runs)
        assess(day)
    return runs, outcomes


def klick_feasibility(klick):
    counts = pool_counts(klick)
    rows = []
    # Matched chamber contrasts at the widest supported same-horizon pair of setpoints.
    h60 = counts.loc[counts["mode"].eq("cycling") & counts.horizon_days.eq(60)]
    for temperature in ("25degC", "40degC"):
        at_temp = h60.loc[h60.temperature.eq(temperature)].set_index("condition")
        targets = [f"DOD{dod}_2C2C_{temperature}" for dod in (20, 80)]
        donors = at_temp.drop(index=targets).loc[lambda data: data.comparable.ge(3)]
        rows.append({
            "configuration": f"chamber day 60, 2C/2C, DoD 80 vs 20, {temperature}",
            "matched_strata": 2, "comparable_counts": "/".join(at_temp.loc[targets].comparable.astype(str)),
            "complete_same_stratum_donors": len(donors), "donor_condition_ids": " ".join(donors.index),
            "comparison": "balanced-only feasible", "limitation": "variance prior lacks three donor conditions",
        })
    calendar = counts.loc[counts["mode"].eq("calendar")].sort_values(["schedule", "temperature"])
    for schedule, block in calendar.groupby("schedule"):
        rows.append({
            "configuration": f"calendar day 289, 40 vs 25 degC, checkup schedule {schedule}",
            "matched_strata": len(block), "comparable_counts": "/".join(block.comparable.astype(str)),
            "complete_same_stratum_donors": 0, "donor_condition_ids": "",
            "comparison": "balanced-only feasible", "limitation": "three per schedule and temperature, no donor conditions",
        })
    rows.append({
        "configuration": "room temperature, screen at days 30, 60 and 90",
        "matched_strata": 0, "comparable_counts": "see klick_pool_counts.csv",
        "complete_same_stratum_donors": 0, "donor_condition_ids": "",
        "comparison": "unsupported",
        "limitation": "mixed embedded protocols at 1C/1C and sparse matched horizons for other protocols",
    })
    return pd.DataFrame(rows)


def run(kit, klick, out):
    panel, donor = kit_panel(kit)
    priors = historical_variance(donor)
    pairs = panel.loc[panel.eligible]
    by_temperature = priors.set_index("nominal_temp_c").shrunk_pp2
    settings = kit.groupby("condition").first()
    groups = sorted(set(pairs.low_condition) | set(pairs.high_condition))
    variance = settings.loc[groups, "nominal_temp_c"].map(by_temperature).to_dict()
    cells = {key: list(group.itertuples(index=False)) for key, group in kit.groupby("condition") if key in groups}
    runs, scores, roles = [], [], []
    for replay in range(REPETITIONS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, replay]))
        match = {condition: dict(zip(("pilot", "repeat", "reserve"),
                                    [cells[condition][i] for i in rng.permutation(3)])) for condition in groups}
        roles.extend({
            "replay": replay, "condition": condition, "role": role, "specimen": row.specimen,
        } for condition, assignments in match.items() for role, row in assignments.items())
        rank = rng.permutation(groups)
        for policy in POLICIES:
            actions, outcomes = run_policy(policy, rank, pairs, match, variance, replay, len(donor))
            runs.extend(actions)
            scores.extend(outcomes)
    exports = {
        "f4_kit_contrasts": panel, "f4_kit_prior": priors,
        "f4_kit_donors": donor[["specimen", "condition", "nominal_temp_c", "target_retention_pp"]],
        "f4_pool_manifest": pd.DataFrame(roles), "f4_allocation_manifest": pd.DataFrame(runs),
        "f4_scores": pd.DataFrame(scores), "f4_klick_feasibility": klick_feasibility(klick),
    }
    for name, result in exports.items():
        result.to_csv(out / f"{name}.csv", index=False)
