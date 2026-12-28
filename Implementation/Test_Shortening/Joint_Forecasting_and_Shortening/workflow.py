"""Reconcile C05A and replay C05C stress and C05D decisions on the matched roles."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
from Implementation.Limited_Data_Evaluation.common import KIT_FULL, REF, Y, Z, interval, model_fit, point, predict, radius
from Implementation.Measurement_Robustness.measurement_errors import ARMS, SCENARIOS, LABEL_SCENARIOS, tolerance_table

from policy import Population, classifications, label_disagreement, replay
from stress import ANCHORS, COMBINED, catalog, changed, label_cases


PERSISTENCE = "persistence"
LINEAR = "linear_regression"
GP = "gaussian_process"
PRIMARY = {(PERSISTENCE, "last_reference"), (LINEAR, "references"), (GP, "full")}
FITS = ((PERSISTENCE, "last_reference"), (LINEAR, "references"), *((GP, arm) for arm in ARMS))
SOURCES = (
    "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv", "Data/Preprocessing/Early_Aging_Forecasting/preparation.json",
    "Implementation/Limited_Data_Evaluation/common.py", "Implementation/Limited_Data_Evaluation/learning.py", "Implementation/Measurement_Robustness/measurement_errors.py",
    "Implementation/Test_Shortening/shadow_decisions.py", "Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv",
    "Results/Tables/Limited_Data_Evaluation/learning_predictions.csv", "Results/Tables/Limited_Data_Evaluation/learning_curves.csv",
    "Results/Tables/Measurement_Robustness/inputs_sensitivity.csv", "Results/Tables/Measurement_Robustness/labels_sensitivity.csv",
    "Results/Tables/Measurement_Robustness/feature_ablations.csv", "Results/Tables/Test_Shortening/heldout_forecasts.csv",
    "Results/Tables/Test_Shortening/risk_savings.csv", "Results/Tables/Knowledge_Reuse/nonlinear_learning.csv",
    "Results/Tables/Knowledge_Reuse/cross_chemistry_gates.csv",
)


def load(workspace, out):
    fingerprint = {}
    for name in SOURCES:
        with (workspace / name).open("rb") as stream:
            fingerprint[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "source_hashes.json").write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    cells = pd.read_csv(workspace / SOURCES[0], dtype={"profile_code": str}).set_index("specimen")
    if len(cells) != 228 or cells.index.has_duplicates or cells[Y].notna().sum() != 225:
        raise ValueError("Unexpected C03 endpoint inventory")
    manifest = pd.read_csv(workspace / "Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv")
    frozen = pd.read_csv(workspace / "Results/Tables/Limited_Data_Evaluation/learning_predictions.csv")
    return cells, manifest, frozen


def fit_fold(cells, subset, profiles, fold, draw, parts, calibration, label_values):
    subsets = dict(tuple(subset.groupby("budget")))
    first = next(iter(subsets.values()))
    assessment = first.loc[first.role.eq("assessment"), "specimen"]
    test = cells.loc[assessment]
    changed_test = {p.key: changed(test, p, fold, draw) for p in profiles}
    for family, level, unit, realization, values in label_cases(test, fold, draw):
        label_values[(family, level, unit, realization)].append((test.index, values))
    for budget, roles in subsets.items():
        if not roles.loc[roles.role.eq("assessment"), "specimen"].reset_index(drop=True).equals(
            assessment.reset_index(drop=True)
        ):
            raise ValueError("Assessment positions changed across original budget roles")
        fit = cells.loc[roles.loc[roles.role.eq("fit"), "specimen"]]
        cal = cells.loc[roles.loc[roles.role.eq("calibration"), "specimen"]]
        if fit[Y].isna().any() or cal[Y].isna().any():
            raise ValueError("C05A development must have observed reference outcomes")
        if (len(cal) != cal.condition.nunique() or set(fit.condition) & set(cal.condition)
                or set(fit.condition) & set(test.condition) or set(cal.condition) & set(test.condition)):
            raise ValueError("Non-disjoint C05A condition roles")
        matched = next(p for p in profiles if p.key == "outage_joint_recalibrated")
        edited_cal, valid_cal = changed(cal, matched, fold, draw, calibration=True)
        for model, arm in FITS:
            primary = (model, arm) in PRIMARY
            features = REF if model == LINEAR else ARMS[arm]
            estimator = model_fit(model, fit, features)
            center, sd = predict(model, estimator, test)
            clean_rad, clean_n = radius(cal, predict(model, estimator, cal)[0])
            noisy_rad, noisy_n = radius(cal.loc[valid_cal], predict(model, estimator, edited_cal.loc[valid_cal])[0])
            for mode, r, available in (("locked_clean", clean_rad, clean_n), ("matched_outage", noisy_rad, noisy_n)):
                rank = int(np.ceil((available + 1) * .9))
                calibration.append(dict(fold=fold, draw=draw, budget=budget, model=model, arm=arm,
                                        calibration=mode, fit_n=len(fit), nominal_cal_n=len(cal), usable_cal_n=available,
                                        order_statistic=rank, radius_pp=r, finite=np.isfinite(r)))
            observed_profiles = [p for p in profiles if p.category == "combined" or primary]
            batch = [p for p in observed_profiles if p.key not in ("clean", "outage_joint_recalibrated")]
            stacked = pd.concat([changed_test[p.key][0] for p in batch], ignore_index=True)
            estimates = stacked.origin_retention_pp.to_numpy() if model == PERSISTENCE else estimator.predict(stacked)
            saved = dict(zip((p.key for p in batch), estimates.reshape(len(batch), len(test))))
            saved["outage_joint_recalibrated"] = saved["outage_joint"]
            parts[(budget, model, arm, "clean")].append((test.index, center, clean_rad, sd))
            for p in observed_profiles:
                if p.key == "clean":
                    continue
                valid = changed_test[p.key][1]
                result = np.where(valid, saved[p.key], np.nan)
                r = noisy_rad if p.key == matched.key else clean_rad
                parts[(budget, model, arm, p.key)].append((test.index, result, r, np.full(len(test), np.nan)))


def aligned(parts, cells):
    blocks = [pd.DataFrame({"pred": x, "rad": r, "sd": sd}, index=ids) for ids, x, r, sd in parts]
    result = pd.concat(blocks)
    if result.index.has_duplicates or set(result.index) != set(cells.index):
        raise ValueError("Every assessment cell must appear once per replay")
    return result.loc[cells.index]


def stats(y, pred, rad, clean):
    paired = np.isfinite(clean) & np.isfinite(pred)
    scored = paired & np.isfinite(y)
    change = np.abs(pred[paired] - clean[paired])
    return {
        "forecast_fraction": np.isfinite(pred).mean(),
        "finite_band_fraction": (np.isfinite(pred) & np.isfinite(rad)).mean(),
        "shift_p90_pp": np.quantile(change, .9) if len(change) else np.nan,
        "mean_shift_pp": change.mean() if len(change) else np.nan,
        "clean_mae_on_same_scored_cells_pp": point(y[scored], clean[scored])["mae_pp"],
        **point(y, pred), **interval(y, pred - rad, pred + rad),
    }


def save_actions(context, population, cells, pred, rad):
    if (context["arm"], context["model"]) not in {("references", LINEAR), ("full", GP)}:
        return []
    selected = (context["budget"] in (30, 50) and context["draw"] == 0
                and context["profile"] in ("clean", "outage_joint", "outage_joint_recalibrated"))
    if not selected:
        return []
    grid = np.array([[90, 0], [90, .5]])
    clear, low = classifications(pred, rad, "bound", grid)
    return [
        pd.DataFrame(dict(**context, guard_pp=guard, threshold_pp=90, specimen=cells.index,
                          condition=cells.condition.to_numpy(), actual_pp=population.y, prediction_pp=pred,
                          lower_pp=pred - rad, upper_pp=pred + rad,
                          action=np.where(c, "shorten", np.where(l, "continue_low", "abstain"))))
        for (_, guard), c, l in zip(grid, clear, low)
    ]


def score_draw(cells, population, draw, profiles, parts, labels):
    y = population.y
    metadata = {p.key: p for p in profiles}
    edited_labels = {key: pd.concat([pd.Series(value, index=ids) for ids, value in items]).loc[cells.index].to_numpy()
                     for key, items in labels.items()}
    metrics, decisions, references, clean_receipts, actions = [], [], [], [], []
    clean = {(budget, model, arm): aligned(items, cells)
             for (budget, model, arm, p), items in parts.items() if p == "clean"}
    for (budget, model, arm, key), items in parts.items():
        p = metadata[key]
        lock = clean[(budget, model, arm)]
        result = lock if key == "clean" else aligned(items, cells)
        pred, rad = (result[column].to_numpy() for column in ("pred", "rad"))
        base = dict(budget=budget, draw=draw, model=model, arm=arm)
        context = dict(**base, profile=key, category=p.category, scenario=p.family, level=p.level,
                       unit=p.unit, stress_realization=p.realization)
        metrics.append(dict(**context, **stats(y, pred, rad, lock.pred.to_numpy())))
        if p.policy:
            decisions.append(pd.DataFrame(dict(**context, rule="bound", **replay(population, pred, rad, "bound"))))
            if model == PERSISTENCE:
                decisions.append(pd.DataFrame(dict(**context, rule="point", **replay(population, pred, rad, "point"))))
                if key == "clean":
                    decisions.append(pd.DataFrame(dict(**context, rule="physical",
                                                       **replay(population, pred, rad, "physical"))))
            actions.extend(save_actions(context, population, cells, pred, rad))
        if key != "clean" or (model, arm) not in PRIMARY:
            continue
        clean_receipts.append(pd.DataFrame(dict(**base, specimen=cells.index, condition=cells.condition.to_numpy(),
                                               actual_pp=y, prediction_pp=pred, lower_pp=pred-rad, upper_pp=pred+rad,
                                               gp_lower_pp=pred-Z*result.sd.to_numpy(),
                                               gp_upper_pp=pred+Z*result.sd.to_numpy())))
        for (family, level, unit, realization), edited in edited_labels.items():
            label_shift = np.abs(edited[np.isfinite(y)] - y[np.isfinite(y)])
            for rule in ("bound", "point") if model == PERSISTENCE else ("bound",):
                references.append(pd.DataFrame(dict(
                    **base, rule=rule, scenario=family, level=level, unit=unit, stress_realization=realization,
                    forecast_fraction=np.isfinite(pred).mean(), shift_p90_pp=np.quantile(label_shift, .9),
                    **point(edited, pred), **interval(edited, pred-rad, pred+rad),
                    **label_disagreement(y, edited, pred, rad, rule))))
    return metrics, decisions, references, clean_receipts, actions


def reconcile(new, old):
    k = ["budget", "draw", "model", "specimen", "condition"]
    scalars = ["actual_pp", "prediction_pp", "lower_pp", "upper_pp", "gp_lower_pp", "gp_upper_pp"]
    pairs = new.merge(old, on=k, validate="one_to_one", suffixes=("", "_source"))
    if len(pairs) != len(old) or len(new) != len(old):
        raise ValueError("Unmatched clean C05A forecast records")
    for field in scalars:
        np.testing.assert_allclose(pairs[field], pairs[f"{field}_source"], atol=1e-8, rtol=0)


def run(workspace, out):
    out.mkdir(parents=True, exist_ok=True)
    cells, manifest, old = load(workspace, out)
    population = Population.from_cells(cells, Y)
    calibration = []
    all_metrics, all_decisions, all_references, all_clean, all_actions = [], [], [], [], []
    # Attach the prior calibration rule and every stress component as a machine-readable contract.
    (out / "scenario_manifest.json").write_text(json.dumps({
        "input_stresses": SCENARIOS, "reference_label_stresses": LABEL_SCENARIOS, "decision_anchor_levels": ANCHORS,
        "combined_recipes_in_order": COMBINED, "seed_scheme": "C05C single factors; disjoint combined assessment/calibration seeds",
        "draw_pairing": "stress realization = development draw modulo available realizations",
        "models": FITS,
    }, indent=2) + "\n", encoding="utf-8")
    with threadpool_limits(limits=1):
        for draw, manifest_draw in manifest.groupby("draw"):
            profiles = tuple(catalog(draw))
            parts, labels = defaultdict(list), defaultdict(list)
            for fold, subset in manifest_draw.groupby("fold"):
                fit_fold(cells, subset, profiles, fold, draw, parts, calibration, labels)
            for bucket, result in zip((all_metrics, all_decisions, all_references, all_clean, all_actions),
                                      score_draw(cells, population, draw, profiles, parts, labels)):
                bucket.extend(result)
            print(f"C05F completed original development draw {draw + 1}/8", flush=True)
    clean = pd.concat(all_clean, ignore_index=True)
    reconcile(clean, old)
    (out / "reconciliation.json").write_text(json.dumps({
        "clean_records_matched": len(clean), "atol_pp": 1e-8,
        "scored_assessment_cells": int(np.isfinite(population.y).sum()), "assessment_cells": len(cells),
        "development_manifest": SOURCES[6],
    }, indent=2) + "\n", encoding="utf-8")
    metrics = pd.DataFrame(all_metrics)
    decisions = pd.concat(all_decisions, ignore_index=True)
    references = pd.concat(all_references, ignore_index=True)
    tables = {"forecast_metrics": metrics, "risk_savings": decisions, "reference_labels": references,
              "fold_calibration": pd.DataFrame(calibration), "clean_forecasts": clean,
              "example_actions": pd.concat(all_actions, ignore_index=True)}
    for name, result in tables.items():
        compression = {"method": "gzip", "mtime": 0} if len(result) > 20_000 else None
        result.to_csv(out / (name + (".csv.gz" if compression else ".csv")), index=False, compression=compression)
    # Keep C05C's tolerance rule per budget and arm. Its required model column encodes the exact fit arm.
    tolerance_dir = out
    input_rows = metrics.loc[metrics.category.eq("input")].copy()
    label_rows = references.loc[references.rule.eq("bound") & references.threshold_pp.eq(95)].copy()
    for data in (input_rows, label_rows):
        data["model"] = data.model + "/" + data.arm + "/" + data.budget.astype(str)
    tolerance_table(input_rows, label_rows, tolerance_dir)
    (out / "c_illustrative_tolerances.csv").replace(out / "measurement_tolerance_screen.csv")
    from charts import render
    render(metrics, decisions, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / ".replay/Test_Shortening/Joint_Forecasting_and_Shortening")
    args = parser.parse_args()
    run(args.workspace, args.out)
