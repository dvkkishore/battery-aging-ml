"""C05C. Feature ablations and isolated perturbations of recorded values."""

import ast

import numpy as np
import pandas as pd

from Implementation.Limited_Data_Evaluation.common import (KIT_DESIGN, KIT_FULL, MODELS, REF, SEED, THERMAL, THROUGHPUT, Y, interval, labeled, model_fit,
                    point, predict, prediction_frame, radius, split_rows)


ARMS = {
    "last_reference": ("origin_retention_pp",), "references": REF,
    "references_conditions": REF + KIT_DESIGN,
    "references_conditions_throughput": REF + KIT_DESIGN + THROUGHPUT, "full": KIT_FULL,
    "full_minus_references": KIT_DESIGN + THROUGHPUT + THERMAL,
    "full_minus_conditions": REF + THROUGHPUT + THERMAL,
    "full_minus_throughput": REF + KIT_DESIGN + THERMAL,
    "full_minus_thermal": REF + KIT_DESIGN + THROUGHPUT,
}
# Levels apply to the existing summarized measurements, not raw cycler waveforms.
SCENARIOS = {
    "capacity_noise": ([.05, .10, .25, .50, 1, 2], "% reading SD", 8),
    "capacity_common_gain": ([.25, .50, 1, 2, 4], "% reading", 2),
    "origin_capacity_bias": ([.10, .25, .50, 1, 2], "% reading", 2),
    "capacity_linear_drift": ([.5, 1, 2, 4, 8], "% per 28 d", 2),
    "capacity_quantization": ([1, 5, 10, 20, 50], "mAh full step", 1),
    "thermal_noise": ([.25, .5, 1, 2, 4], "°C SD", 8),
    "thermal_bias": ([.25, .50, 1, 2, 4], "°C", 2),
    "thermal_quantization": ([.25, 1, 2, 4], "°C full step", 1),
    "throughput_gain": ([1, 5, 10, 20, 40], "% reading", 2),
    "time_quantization": ([1, 6, 12, 24], "h full step", 1),
    "optional_missing": ([.10, .25, .50, 1], "fraction masked", 8),
    "cold_thermal_outage": ([1], "mask cold settings", 1),
    "latest_reference_missing": ([.10, .25, .50, 1], "fraction masked", 8),
}
LABEL_SCENARIOS = {
    "reference_independent_noise": ([.05, .10, .25, .50, 1, 2], "% reading SD", 8),
    "reference_common_gain": ([.25, .50, 1, 2, 4], "% reading", 2),
    "followup_reference_bias": ([.10, .25, .50, 1, 2], "% reading", 2),
    "followup_reference_drift": ([.50, 1, 2, 4, 8], "% per 28 d", 2),
}
TOLERANCES = (.25, .50)


def quantize(value, step):
    return np.round(value / step) * step


def perturb(frame, scenario, level, draw, r):
    edited = frame.copy()
    sign = 2 * draw - 1
    valid = np.ones(len(frame), dtype=bool)
    if scenario in {"capacity_noise", "capacity_common_gain", "origin_capacity_bias", "capacity_linear_drift",
                    "capacity_quantization"}:
        base = frame.baseline_ah.to_numpy().copy()
        origin = (frame.baseline_ah * frame.origin_retention_pp / 100).to_numpy().copy()
        if scenario == "capacity_noise":
            base *= 1 + r.normal(0, level / 100, len(frame))
            origin *= 1 + r.normal(0, level / 100, len(frame))
        elif scenario == "capacity_common_gain":
            base *= 1 + sign * level / 100
            origin *= 1 + sign * level / 100
        elif scenario == "origin_capacity_bias":
            origin *= 1 + sign * level / 100
        elif scenario == "capacity_linear_drift":
            origin *= 1 + sign * level / 100 * frame.origin_age_days.to_numpy() / 28
        else:
            base = quantize(base, level / 1000)
            origin = quantize(origin, level / 1000)
        edited["baseline_ah"], edited["origin_retention_pp"] = base, 100 * origin / base
    elif scenario.startswith("thermal_"):
        absolute = frame.operating_temp_offset_c + frame.nominal_temp_c
        if scenario == "thermal_noise":
            absolute += r.normal(0, level, len(frame))
        elif scenario == "thermal_bias":
            absolute += sign * level
        else:
            absolute = quantize(absolute, level)
        edited["operating_temp_offset_c"] = absolute - frame.nominal_temp_c
    elif scenario == "throughput_gain":
        edited["log1p_operating_discharge_ah"] = np.log1p(frame.operating_discharge_ah * (1 + sign * level / 100))
    elif scenario == "time_quantization":
        edited["origin_age_days"] = quantize(frame.origin_age_days, level / 24)
    elif scenario == "optional_missing":
        edited.loc[r.random(len(frame)) < level, [*THROUGHPUT, *THERMAL]] = np.nan
    elif scenario == "cold_thermal_outage":
        edited.loc[frame.nominal_temp_c.eq(0), list(THERMAL)] = np.nan
    elif scenario == "latest_reference_missing":
        valid = r.random(len(frame)) >= level
    else:
        raise ValueError(f"Unknown input perturbation: {scenario}")
    return edited, valid


def label_perturb(frame, scenario, level, draw, r):
    base, followup = frame.baseline_ah.to_numpy().copy(), frame.followup_ah.to_numpy().copy()
    sign = 2 * draw - 1
    if scenario == "reference_independent_noise":
        base *= 1 + r.normal(0, level / 100, len(frame))
        followup *= 1 + r.normal(0, level / 100, len(frame))
    elif scenario == "reference_common_gain":
        base *= 1 + sign * level / 100
        followup *= 1 + sign * level / 100
    elif scenario == "followup_reference_bias":
        followup *= 1 + sign * level / 100
    elif scenario == "followup_reference_drift":
        duration = frame.origin_age_days + frame.followup_days
        followup *= 1 + sign * level / 100 * duration.to_numpy() / 28
    else:
        raise ValueError(f"Unknown reference perturbation: {scenario}")
    return 100 * followup / base


def scenarios(catalog, fold):
    for kind, (family, (levels, unit, repeats)) in enumerate(catalog.items()):
        for level in levels:
            for draw in range(repeats):
                # Common random numbers across magnitudes and model arms.
                rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, kind, draw]))
                yield (family, level, unit, draw), rng


def scenario_summary(rows, kind, out):
    records = []
    for key, parts in rows.items():
        name, family, level, unit, draw = key
        actual, predicted, shifted, clean_actual, rad = (np.concatenate(v) for v in zip(*parts))
        comparison = predicted if kind == "inputs" else actual
        baseline = shifted if kind == "inputs" else clean_actual
        usable = np.isfinite(comparison) & np.isfinite(baseline)
        drift = np.abs(comparison[usable] - baseline[usable])
        flips = (actual[usable] >= 95) != (clean_actual[usable] >= 95)
        scored_selected = np.isfinite(actual) & np.isfinite(predicted)
        records.append({
            "model": name, "scenario": family, "level": level, "unit": unit, "draw": draw,
            "forecast_fraction": np.isfinite(predicted).mean(),
            "shift_p90_pp": float(np.quantile(drift, .9)) if len(drift) else np.nan,
            "mean_shift_pp": drift.mean() if len(drift) else np.nan,
            "threshold_95_label_flips": int(flips.sum()),
            **point(actual, predicted), **interval(actual, predicted - rad, predicted + rad),
            "clean_mae_on_same_scored_cells_pp": point(clean_actual[scored_selected],
                                                      shifted[scored_selected])["mae_pp"],
        })
    frame = pd.DataFrame(records)
    frame.to_csv(out / f"c_{kind}_sensitivity.csv", index=False)
    return frame


def tolerance_table(input_results, label_results, out):
    records = []
    for kind, data in (("inputs", input_results), ("labels", label_results)):
        grouped = data.groupby(["model", "scenario", "unit"])
        for (model, family, unit), group in grouped:
            levels = group.groupby("level").agg(max_p90=("shift_p90_pp", "max"), min_coverage=("forecast_fraction", "min"))
            for tolerance in TOLERANCES:
                # Require every studied lower level to pass as well.
                prefix = (levels.max_p90.le(tolerance) & levels.min_coverage.eq(1)).cummin()
                passing = levels.index[prefix]
                nonpassing = levels.index[~prefix]
                records.append({
                    "kind": kind, "model": model, "scenario": family, "unit": unit,
                    "tolerance_pp": tolerance, "largest_passing_tested_level": max(passing, default=np.nan),
                    "first_nonpassing_tested_level": min(nonpassing, default=np.nan),
                })
    pd.DataFrame(records).to_csv(out / "c_illustrative_tolerances.csv", index=False)


def run(cells, partitions, tuned, workspace, out):
    ablation, frozen = [], []
    input_rows, label_rows = {}, {}
    for fold, manifest in partitions.groupby("outer_fold"):
        fit, cal, test = split_rows(cells, manifest)
        fit, cal = labeled(fit), labeled(cal)
        parameters = ast.literal_eval(tuned.loc[fold, "parameters"])
        gp_by_arm = {}
        for arm, features in ARMS.items():
            estimator = model_fit("gaussian_process", fit, features, parameters)
            gp_by_arm[arm] = estimator
            r, n = radius(cal, predict("gaussian_process", estimator, cal)[0], grouped=True)
            pred, sd = predict("gaussian_process", estimator, test)
            ablation.append(prediction_frame(test, pred, sd, r, fold=fold, arm=arm, calibration_groups=n))
        estimators = {"gaussian_process": gp_by_arm["full"],
                      "linear_regression": model_fit("linear_regression", fit, REF), "persistence": None}
        edits = [(key, *perturb(test, key[0], key[1], key[3], rng)) for key, rng in scenarios(SCENARIOS, fold)]
        label_edits = [(key, label_perturb(test, key[0], key[1], key[3], rng))
                       for key, rng in scenarios(LABEL_SCENARIOS, fold)]
        targets = test[Y].to_numpy()
        for name, predictor in estimators.items():
            pred, sd = predict(name, predictor, test)
            r, n = radius(cal, predict(name, predictor, cal)[0], grouped=True)
            lock = prediction_frame(test, pred, sd, r, fold=fold, model=name, calibration_groups=n)
            lock["nominal_temp_c"] = test.nominal_temp_c.to_numpy()
            lock["age_mode"] = test.age_mode.to_numpy()
            lock["stop_reason"] = test.publisher_stop_reason.to_numpy()
            lock["planned_to_target_days"] = 21
            lock["observed_to_target_days"] = test.followup_days.to_numpy()
            frozen.append(lock)
            if name == "persistence":
                continue
            # Batch all perturbed snapshots through the frozen preprocessing and estimator.
            combined = pd.concat([frame for _, frame, _ in edits], ignore_index=True)
            vals = predictor.predict(combined).reshape(len(edits), len(test))
            for (key, _, valid), readout in zip(edits, vals):
                shifted = np.where(valid, readout, np.nan)
                input_rows.setdefault((name, *key), []).append((targets, shifted, pred, targets, np.full(len(test), r)))
            for key, noisy_y in label_edits:
                label_rows.setdefault((name, *key), []).append((noisy_y, pred, pred, targets, np.full(len(test), r)))
    ablation = pd.concat(ablation, ignore_index=True)
    ablation.to_csv(out / "c_ablation_predictions.csv", index=False)
    summary = []
    for arm, group in ablation.groupby("arm", sort=False):
        summary.append({"arm": arm, **point(group.actual_pp, group.prediction_pp),
                        **interval(group.actual_pp, group.lower_pp, group.upper_pp)})
    pd.DataFrame(summary).to_csv(out / "c_feature_ablations.csv", index=False)
    tolerance_table(scenario_summary(input_rows, "inputs", out), scenario_summary(label_rows, "labels", out), out)
    frozen = pd.concat(frozen, ignore_index=True)
    verify_c03(frozen, workspace)
    frozen.to_csv(out / "d_heldout_forecasts.csv", index=False)
    return frozen


def verify_c03(frozen, workspace):
    existing = pd.read_csv(workspace / "Results/Tables/Early_Aging_Forecasting/predictions.csv")
    compare = existing.loc[existing.regime.eq("condition") & (
        (existing.model.eq("gaussian_process") & existing.input_arm.eq("conditions_exposure")) |
        (existing.model.isin(["linear_regression", "persistence"]) & existing.input_arm.eq("reference")))]
    joined = frozen.loc[frozen.actual_pp.notna()].merge(compare, on=["specimen", "model"], validate="one_to_one",
                                                        suffixes=("", "_c03"))
    if len(joined) != 225 * len(MODELS):
        raise ValueError("Incomplete C03 prediction reconciliation")
    for col in ("actual_pp", "prediction_pp", "lower_pp", "upper_pp"):
        np.testing.assert_allclose(joined[col], joined[f"{col}_c03"], atol=1e-8, rtol=0)
