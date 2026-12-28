"""Fit the KIT forecasting comparators with nested, manifest-based assessment."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from Data.Preprocessing.prepare_kit import FEATURE_SETS, HORIZON


SEED = 20261216
ALPHA = 0.10
TARGET = "target_retention_pp"
BASELINES = ("persistence", "linear_trend")
MODELS = BASELINES + ("linear_regression", "ridge", "gaussian_process")
REGIMES = {"specimen": (3, 2), "condition": (5, 3)}
RIDGE_ALPHAS = (0.01, 0.1, 1, 10, 100)
GP_GRID = tuple(itertools.product((0.6, 2.5, 8.0), (0.03, 0.15, 0.50)))


def folds(cells, regime, n_folds, rng):
    """Distribute specimens within conditions or distribute whole conditions within modes."""
    assignment = pd.Series(index=cells.index, dtype=int)
    if regime == "specimen":
        offset = 0
        for _, group in cells.groupby("condition", sort=True):
            ids = rng.permutation(group.index.to_numpy())
            assignment.loc[ids] = (offset + np.arange(len(ids))) % n_folds
            offset += len(ids)
    else:
        for _, group in cells.groupby("age_mode", sort=True):
            conditions = rng.permutation(group.condition.unique())
            by_condition = dict(zip(conditions, np.arange(len(conditions)) % n_folds))
            assignment.loc[group.index] = group.condition.map(by_condition)
    return assignment.astype(int)


def calibration_ids(development, regime, rng):
    if regime == "condition":
        groups = []
        for _, subset in development.groupby("age_mode", sort=True):
            conditions = rng.permutation(subset.condition.unique())
            groups.extend(conditions[: max(1, round(len(conditions) * 0.20))])
        return development.index[development.condition.isin(groups)]
    conditions = development.groupby("condition").size()
    candidates = conditions.index[conditions.ge(2)]
    chosen = rng.permutation(candidates)[: len(candidates) // 2]
    return [rng.choice(development.index[development.condition.eq(condition)]) for condition in chosen]


def make_manifest(eligibility, seed=SEED):
    """Assign roles using IDs and design fields for everyone eligible at cutoff."""
    cells = eligibility.loc[eligibility.cutoff_s.notna()].sort_values("specimen").set_index("specimen")
    partitions = []
    for r, (regime, (n_outer, n_inner)) in enumerate(REGIMES.items()):
        outer_rng = np.random.default_rng(np.random.SeedSequence([seed, r]))
        outer = folds(cells, regime, n_outer, outer_rng)
        for fold in range(n_outer):
            rng = np.random.default_rng(np.random.SeedSequence([seed, r, fold]))
            test = outer.eq(fold)
            dev = cells.loc[~test]
            cal = calibration_ids(dev, regime, rng)
            fit = dev.drop(index=cal)
            inner = folds(fit, regime, n_inner, rng)
            partition = cells[["condition", "age_mode", "status"]].copy()
            partition["regime"] = regime
            partition["outer_fold"] = fold
            partition["role"] = "fit"
            partition.loc[cal, "role"] = "calibration"
            partition.loc[test, "role"] = "test"
            partition["inner_fold"] = inner.astype("Int64")
            partitions.append(partition.reset_index())
    return pd.concat(partitions, ignore_index=True)


def learned_model(model, arm, parameters=None):
    numeric, categorical = FEATURE_SETS[arm]
    transformers = [("number", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                             StandardScaler()), numeric)]
    if categorical:
        transformers.append(("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    if model == "linear_regression":
        estimator = LinearRegression()
    elif model == "ridge":
        estimator = Ridge(alpha=parameters)
    else:
        length, noise = parameters
        kernel = ConstantKernel(1.0, "fixed") * Matern(length, "fixed", nu=1.5) + WhiteKernel(noise, "fixed")
        estimator = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, optimizer=None, normalize_y=True)
    return make_pipeline(ColumnTransformer(transformers), estimator)


def tune(model, arm, fit, inner_ids):
    grid = RIDGE_ALPHAS if model == "ridge" else GP_GRID
    audits = []
    for params in grid:
        errors = []
        for fold in sorted(inner_ids.unique()):
            in_validation = inner_ids.eq(fold)
            train, val = fit.loc[~in_validation], fit.loc[in_validation]
            estimator = learned_model(model, arm, params).fit(train, train[TARGET])
            errors.extend(np.abs(estimator.predict(val) - val[TARGET]))
        audits.append((params, float(np.mean(errors))))
    best = min(audits, key=lambda score: score[1])[0]
    return best, audits


def baseline_predictions(table, model):
    current = table.origin_retention_pp
    if model == "persistence":
        return current.to_numpy()
    return (current + (current - 100) * HORIZON / table.origin_age_days).to_numpy()


def interval_radius(calibration, prediction, regime):
    residuals = np.abs(calibration[TARGET].to_numpy() - prediction)
    scores = pd.Series(residuals, index=calibration.index)
    if regime == "condition":
        scores = scores.groupby(calibration.condition).max()
    ordered = np.sort(scores.to_numpy())
    rank = int(np.ceil((len(ordered) + 1) * (1 - ALPHA)))
    radius = ordered[rank - 1] if rank <= len(ordered) else np.inf
    return radius, len(ordered), rank


def run_fold(data, partition, regime, fold):
    partition = partition.set_index("specimen")
    scored = partition.loc[partition.index.intersection(data.index)]
    fit = data.loc[scored.index[scored.role.eq("fit")]]
    cal = data.loc[scored.index[scored.role.eq("calibration")]]
    test = data.loc[scored.index[scored.role.eq("test")]]
    rows, tuning = [], []
    for arm in FEATURE_SETS:
        for model in MODELS:
            gp_std = np.full(len(test), np.nan)
            if model in BASELINES:
                pred, cal_pred = baseline_predictions(test, model), baseline_predictions(cal, model)
            else:
                params = None
                if model != "linear_regression":
                    params, scores = tune(model, arm, fit, scored.loc[fit.index, "inner_fold"])
                    tuning.extend({
                        "regime": regime, "outer_fold": fold, "input_arm": arm, "model": model,
                        "parameters": str(value), "inner_mae_pp": mae, "selected": value == params,
                    } for value, mae in scores)
                estimator = learned_model(model, arm, params).fit(fit, fit[TARGET])
                cal_pred = estimator.predict(cal)
                if model == "gaussian_process":
                    pred, gp_std = estimator.predict(test, return_std=True)
                else:
                    pred = estimator.predict(test)
            radius, n_calibration, rank = interval_radius(cal, cal_pred, regime)
            gp_radius = norm.ppf(1 - ALPHA / 2) * gp_std
            rows.append(pd.DataFrame({
                "specimen": test.index, "condition": test.condition.to_numpy(), "age_mode": test.age_mode.to_numpy(),
                "nominal_temp_c": test.nominal_temp_c.to_numpy(), "regime": regime, "outer_fold": fold,
                "input_arm": arm, "model": model, "actual_pp": test[TARGET].to_numpy(),
                "prediction_pp": pred, "fit_cells": len(fit), "calibration_cells": len(cal),
                "calibration_units": n_calibration, "calibration_rank": rank,
                "condition_in_fit": test.condition.isin(fit.condition).to_numpy(),
                "lower_pp": pred - radius, "upper_pp": pred + radius,
                "gp_lower_pp": pred - gp_radius, "gp_upper_pp": pred + gp_radius,
            }))
    return rows, tuning


def train(prepared, out, seed):
    eligibility = pd.read_csv(prepared / "eligibility.csv", dtype={"profile_code": str})
    data = pd.read_csv(prepared / "examples.csv", dtype={"profile_code": str}).set_index("specimen")
    expected = set(eligibility.loc[eligibility.status.eq("scored"), "specimen"])
    if set(data.index) != expected or data.index.has_duplicates or not np.isfinite(data[TARGET]).all():
        raise ValueError("Inconsistent prepared outcomes")
    manifest = make_manifest(eligibility, seed)
    rows, tuning = [], []
    with threadpool_limits(limits=1):
        for (regime, fold), partition in manifest.groupby(["regime", "outer_fold"], sort=False):
            results, candidates = run_fold(data, partition, regime, fold)
            rows.extend(results)
            tuning.extend(candidates)
            print(f"{regime} outer fold {fold + 1} completed", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out / "split_manifest.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.prepared, args.out, args.seed)
