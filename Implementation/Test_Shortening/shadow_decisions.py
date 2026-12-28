"""C05D. Shadow-rule evaluation on locked whole-condition predictions."""

import numpy as np
import pandas as pd
from scipy.stats import beta


THRESHOLDS = (85, 90, 95, 98)
GUARDS = (0, .5, 1, 2, 4, 8)
RISK_ALPHA = .05
POLICIES = {
    "physical_continuation": ("persistence", "physical"),
    "persistence_point": ("persistence", "point"),
    "persistence_lower_bound": ("persistence", "bound"),
    "linear_lower_bound": ("linear_regression", "bound"),
    "gpr_lower_bound": ("gaussian_process", "bound"),
}


def upper95(count, units):
    if not units:
        return np.nan
    return 1.0 if count == units else float(beta.ppf(1 - RISK_ALPHA, count + 1, units - count))


def actions(records, rule, threshold, guard):
    valid = np.isfinite(records.prediction_pp)
    if rule == "physical":
        return np.repeat("continue_physical", len(records))
    if rule == "point":
        return np.where(~valid, "abstain", np.where(records.prediction_pp >= threshold, "shorten", "continue_low"))
    valid &= np.isfinite(records.lower_pp) & np.isfinite(records.upper_pp)
    return np.where(~valid, "abstain",
                    np.where(records.lower_pp - guard >= threshold, "shorten",
                             np.where(records.upper_pp < threshold, "continue_low", "abstain")))


def assess(record, count, groups, scenario):
    shortened = record.action.eq("shorten")
    unknown = record.actual_pp.isna()
    adverse = record.observed_below_threshold
    false = shortened & (adverse | (unknown & (scenario == "all_unobserved_adverse")))
    per_condition = pd.DataFrame({"clearance": shortened, "false": false}).groupby(record.condition).any()
    n, n_clear, k_false = count, int(shortened.sum()), int(false.sum())
    c_clear, c_false = int(per_condition.clearance.sum()), int(per_condition["false"].sum())
    days = record.observed_to_target_days
    safe = shortened & ~unknown & ~adverse
    return {
        "missing_outcome_scenario": scenario, "eligible_cells": n, "eligible_conditions": groups,
        "shorten_cells": n_clear, "shorten_fraction": n_clear / n, "abstentions": int(record.action.eq("abstain").sum()),
        "abstention_fraction": record.action.eq("abstain").mean(), "adverse_observed_total": int(adverse.sum()),
        "missing_total": int(unknown.sum()), "missing_among_shortened": int((unknown & shortened).sum()),
        "observed_false_clearances": int((shortened & adverse).sum()), "false_clearances": k_false,
        "false_per_clearance": k_false / n_clear if n_clear else np.nan, "false_per_eligible": k_false / n,
        "cell_upper95_per_clearance": upper95(k_false, n_clear), "cell_upper95_per_eligible": upper95(k_false, n),
        "conditions_with_shortening": c_clear, "conditions_with_any_false": c_false,
        "condition_false_per_clearance_group": c_false / c_clear if c_clear else np.nan,
        "condition_false_per_eligible_group": c_false / groups,
        "condition_upper95_per_clearance_group": upper95(c_false, c_clear),
        "condition_upper95_per_eligible_group": upper95(c_false, groups),
        "planned_exposure_days_proxy": record.loc[shortened, "planned_to_target_days"].sum(),
        "observed_exposure_days_proxy": record.loc[shortened & ~unknown, "observed_to_target_days"].sum(),
        "observed_correct_clearance_days_proxy": days.loc[safe].sum(),
    }


def run(forecasts, out):
    cases, summaries = [], []
    for policy, (model, rule) in POLICIES.items():
        pred = forecasts.loc[forecasts.model.eq(model)]
        for threshold in THRESHOLDS:
            for guard in GUARDS if rule == "bound" else (0,):
                record = pred.assign(policy=policy, threshold_pp=threshold, guard_pp=guard,
                                     action=actions(pred, rule, threshold, guard),
                                     observed_below_threshold=pred.actual_pp.lt(threshold))
                cases.append(record)
                for scenario in ("all_unobserved_nonadverse", "all_unobserved_adverse"):
                    summaries.append({
                        "policy": policy, "threshold_pp": threshold, "guard_pp": guard,
                        **assess(record, len(pred), pred.condition.nunique(), scenario),
                    })
    pd.concat(cases, ignore_index=True).to_csv(out / "d_shadow_actions.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "d_risk_savings.csv", index=False)
