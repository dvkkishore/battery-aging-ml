"""Score the common forecasts, stress tests, and C05D shadow rules."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import beta


KEY = ["dataset", "regime", "fold", "draw", "cap", "method", "scenario"]
THRESHOLDS = (85, 90, 95, 98)
GUARDS = (0, .5, 1, 2, 4, 8)


@lru_cache(maxsize=16384)
def upper95(errors, trials):
    if trials == 0:
        return np.nan
    return 1. if errors == trials else beta.ppf(.95, errors+1, trials-errors)


def metric(frame):
    scored = frame.actual_pp.notna() & frame.prediction_pp.notna()
    finite = scored & np.isfinite(frame.low_pp) & np.isfinite(frame.high_pp)
    error = frame.loc[scored, "prediction_pp"] - frame.loc[scored, "actual_pp"]
    intervals = frame.loc[finite]
    covered = intervals.actual_pp.between(intervals.low_pp, intervals.high_pp)
    simultaneous = covered.groupby(intervals.condition).all()
    return dict(assessment_n=len(frame), missing_outcomes=int(frame.actual_pp.isna().sum()),
                scored_n=int(scored.sum()), forecast_fraction=frame.prediction_pp.notna().mean(),
                mae_pp=error.abs().mean(), macro_mae_pp=error.abs().groupby(frame.condition).mean().mean(),
                rmse_pp=np.sqrt((error**2).mean()), signed_pp=error.mean(), interval_n=len(intervals),
                coverage=covered.mean(), condition_coverage=simultaneous.mean(),
                width_pp=(intervals.high_pp-intervals.low_pp).mean(),
                calibration_groups=frame.calibration_groups.iloc[0])


def shadow_arrays(frame):
    groups, condition_ids = np.unique(frame.condition, return_inverse=True)
    return (len(groups), condition_ids, frame.prediction_pp.to_numpy(), frame.low_pp.to_numpy(),
            frame.high_pp.to_numpy(), frame.actual_pp.to_numpy(), frame.nominal_horizon_days.to_numpy(),
            frame.followup_days.to_numpy())


def shadow(frame, rule, threshold, guard, arrays=None):
    n_groups, condition_ids, prediction, lo, hi, actual, nominal, recorded = (
        shadow_arrays(frame) if arrays is None else arrays
    )
    finite = np.isfinite(prediction)
    if rule == "physical":
        clear = abstain = np.zeros(len(frame), dtype=bool)
    elif rule == "point":
        clear, abstain = finite & (prediction >= threshold), ~finite
    else:
        usable = finite & np.isfinite(lo) & np.isfinite(hi)
        clear = usable & (lo-guard >= threshold)
        abstain = ~usable | (~clear & (hi >= threshold))
    missing = ~np.isfinite(actual)
    bad = clear & (actual < threshold)
    worst = bad | (clear & missing)
    clear_groups = np.unique(condition_ids[clear]).size
    false_groups = np.unique(condition_ids[worst]).size
    count = int(clear.sum())
    return dict(eligible_n=len(frame), conditions=n_groups, clear_n=count,
                clear_fraction=clear.mean(), abstention=abstain.mean(), missing_outcomes=int(missing.sum()),
                missing_clearances=int((clear & missing).sum()), false_clearances=int(bad.sum()),
                worst_false_clearances=int(worst.sum()),
                worst_false_per_clearance=worst.sum()/count if count else np.nan,
                false_clearance_groups_worst=false_groups, clearance_groups=clear_groups,
                group_upper95_per_clearance=upper95(false_groups, clear_groups),
                group_upper95_per_eligible=upper95(false_groups, n_groups),
                nominal_clock_units_per_test=np.nansum(nominal[clear])/len(frame),
                recorded_units_correct=np.nansum(recorded[clear & ~missing & ~bad]))


def evaluate(cases, out):
    metrics, decisions = [], []
    clean = cases.loc[cases.scenario.eq("clean"), KEY[:-1] + ["specimen", "prediction_pp"]].rename(
        columns={"prediction_pp": "clean_pp"})
    cases = cases.merge(clean, on=KEY[:-1]+["specimen"], validate="many_to_one")
    cases["shift_pp"] = (cases.prediction_pp-cases.clean_pp).abs()
    for fields, frame in cases.groupby(KEY, sort=True):
        context = dict(zip(KEY, fields))
        scopes = [("all_assigned", frame)]
        if context["regime"] == "specimen":
            scopes += [("seen_condition", frame.loc[frame.in_fit_condition])]
        for scope, rows in scopes:
            if rows.empty:
                continue
            metrics.append(dict(**context, scope=scope, shift_p90_pp=rows.shift_pp.quantile(.9), **metric(rows)))
            if context["regime"] == "specimen" and scope == "all_assigned":
                continue
            if context["method"].startswith("ablation_"):
                continue
            arrays = shadow_arrays(rows)
            rules = ("bound", "physical", "point") if context["method"] == "A_persistence" else ("bound",)
            for rule in rules:
                for threshold in THRESHOLDS:
                    for guard in GUARDS if rule == "bound" else (0,):
                        decisions.append(dict(**context, scope=scope, rule=rule, threshold_pp=threshold, guard_pp=guard,
                                              **shadow(rows, rule, threshold, guard, arrays)))
    scores = pd.DataFrame(metrics)
    scores.to_csv(out/"fold_metrics.csv", index=False)
    forecasts = pd.DataFrame(decisions)
    forecasts.to_csv(out/"shadow_risk.csv.gz", compression={"method":"gzip", "mtime":0}, index=False)
    summary = scores.groupby(["dataset","regime","scope","cap","method","scenario"]).agg(
        replicates=("mae_pp","count"), median_mae_pp=("mae_pp","median"),
        mae_q25_pp=("mae_pp",lambda x:x.quantile(.25)), mae_q75_pp=("mae_pp",lambda x:x.quantile(.75)),
        median_macro_mae_pp=("macro_mae_pp","median"), median_rmse_pp=("rmse_pp","median"),
        median_signed_pp=("signed_pp","median"), median_coverage=("coverage","median"),
        median_condition_coverage=("condition_coverage","median"),
        median_width_pp=("width_pp","median"), finite_replications=("coverage","count"),
        median_forecast_fraction=("forecast_fraction","median"), median_shift_p90_pp=("shift_p90_pp","median"),
        median_assessment_n=("assessment_n","median"), median_missing_outcomes=("missing_outcomes","median"),
    ).reset_index()
    summary.to_csv(out/"comparison.csv", index=False)
    primary = scores.loc[scores.scenario.eq("clean") & scores.method.isin(["B_selected","A_lr","A_gp_full"])]
    pair = primary.pivot(index=KEY[:5]+["scope"], columns="method", values="mae_pp").reset_index()
    for name in ("A_lr","A_gp_full"):
        pair["B_minus_"+name] = pair.B_selected-pair[name]
    pair.to_csv(out/"paired_deltas.csv", index=False)
    return summary, forecasts
