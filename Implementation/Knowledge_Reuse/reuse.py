"""Cold/warm KIT source reuse with matched, disjoint target label roles."""

import time

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import LinearRegression


Y = "target_retention_pp"
SEED = 20261217
BUDGETS = ((6, 4, 2), (10, 7, 3), (14, 9, 5), (18, 9, 9))
FOLDS = 4
DRAWS = 8
PENALTY = 4.0
ALPHA = .10
Z = ndtri(1 - ALPHA / 2)


def points(y, q):
    keep = np.isfinite(y) & np.isfinite(q)
    e = q[keep] - y[keep]
    return {"n_scored": len(e), "mae_pp": np.abs(e).mean(), "rmse_pp": np.sqrt(np.square(e).mean()),
            "bias_pp": e.mean()}


def band(y, lo, hi):
    y, lo, hi = map(np.asarray, (y, lo, hi))
    keep = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not keep.any():
        return {"interval_n": 0, "coverage": np.nan, "width_pp": np.nan}
    return {"interval_n": int(keep.sum()), "coverage": ((lo[keep] <= y[keep]) & (y[keep] <= hi[keep])).mean(),
            "width_pp": (hi[keep] - lo[keep]).mean()}


def calibrated(residuals):
    values = np.sort(np.abs(residuals))
    rank = int(np.ceil((len(values) + 1) * (1 - ALPHA)))
    return float(values[rank - 1]) if rank <= len(values) else np.inf


def memoryless_features(data):
    # Declared origin-reference scaling. No target distribution statistics are used.
    return ((data.origin_retention_pp.to_numpy() - 95) / 5).reshape(-1, 1)


def gain(data):
    return data[Y].to_numpy() - data.origin_retention_pp.to_numpy()


def basis(data):
    return np.column_stack((np.ones(len(data)), memoryless_features(data)))


def shrunk(fit, prior):
    design = basis(fit)
    return np.linalg.solve(design.T @ design + PENALTY * np.eye(2), design.T @ gain(fit) + PENALTY * prior)


def condition_folds(target):
    groups = target.drop_duplicates("condition").sort_values("condition")
    partitions = []
    rng = np.random.default_rng(SEED)
    for _, frame in groups.groupby("nominal_temp_c"):
        ids = rng.permutation(frame.condition)
        partitions.extend(dict(condition=condition, fold=i % FOLDS) for i, condition in enumerate(ids))
    return pd.DataFrame(partitions).set_index("condition").fold


def roles(candidate, rng):
    drawn = [rng.choice(frame.index.to_numpy()) for _, frame in candidate.groupby("condition")]
    order = rng.permutation(drawn)
    cursor = 0
    fit, cal = [], []
    for size, nfit, ncal in BUDGETS:
        split = cursor + nfit - len(fit)
        if size > len(order) or size - split != ncal - len(cal):
            raise ValueError(f"Target groups cannot support budget {size}")
        fit.extend(order[cursor:split])
        cal.extend(order[split:size])
        cursor = size
        yield size, list(fit), list(cal)


def estimates(source_prior, method, fit, cal, test):
    t0 = time.perf_counter()
    if method == "target_linear":
        model = LinearRegression().fit(memoryless_features(fit), gain(fit))
    elif method == "target_gpr":
        kernel = Matern(2.5, "fixed", nu=1.5) + WhiteKernel(.15, "fixed")
        model = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True, alpha=1e-8)
        model.fit(memoryless_features(fit), gain(fit))
    elif method == "target_shrunk":
        beta = shrunk(fit, np.zeros(2))
    elif method == "source_assisted":
        beta = shrunk(fit, source_prior)
    elif method == "source_only":
        beta = source_prior
    else:
        beta = np.zeros(2)
    fit_seconds = time.perf_counter() - t0
    std = np.full(len(test), np.nan)

    def predicted(frame, uncertainty=False):
        x = memoryless_features(frame)
        if method == "target_linear":
            result = model.predict(x)
        elif method == "target_gpr":
            if uncertainty:
                return model.predict(x, return_std=True)
            result = model.predict(x)
        else:
            result = basis(frame) @ beta
        return result

    t1 = time.perf_counter()
    if method == "target_gpr":
        residual, std = predicted(test, uncertainty=True)
    else:
        residual = predicted(test)
    r = calibrated(gain(cal) - predicted(cal))
    prediction_seconds = time.perf_counter() - t1
    return residual + test.origin_retention_pp.to_numpy(), std, r, fit_seconds, prediction_seconds


def run(kit, out):
    cyc = kit.loc[kit.age_mode.eq("cycle") & kit.cutoff_s.notna()].copy()
    manifests, prediction, costs, source_receipts = [], [], [], []
    methods = ("persistence", "source_only", "target_linear", "target_shrunk", "source_assisted", "target_gpr")
    for direction, target_temps in (("warm_to_cold", [0, 10]), ("cold_to_warm", [25, 40])):
        target = cyc.loc[cyc.nominal_temp_c.isin(target_temps)]
        source = cyc.loc[~cyc.nominal_temp_c.isin(target_temps) & cyc[Y].notna()]
        started = time.perf_counter()
        prior = np.linalg.lstsq(basis(source), gain(source), rcond=None)[0]
        source_receipts.append({
            "direction": direction, "source_cells": len(source), "source_conditions": source.condition.nunique(),
            "prior_intercept": prior[0], "prior_slope": prior[1], "source_fit_seconds": time.perf_counter() - started,
            "source_origin_min_pp": source.origin_retention_pp.min(), "source_origin_max_pp": source.origin_retention_pp.max(),
        })
        fold_ids = target.condition.map(condition_folds(target))
        for fold in range(FOLDS):
            test = target.loc[fold_ids.eq(fold)]
            avail = target.loc[fold_ids.ne(fold) & target[Y].notna()]
            for draw in range(DRAWS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, draw]))
                for budget, fit_ids, cal_ids in roles(avail, rng):
                    fit, cal = target.loc[fit_ids], target.loc[cal_ids]
                    ctx = {"direction": direction, "fold": fold, "draw": draw, "budget": budget}
                    for role, frame in (("fit", fit), ("calibration", cal), ("assessment", test)):
                        manifests.extend({**ctx, "role": role, "specimen": idx, "condition": row.condition,
                                          "observable_outcome": pd.notna(row[Y])} for idx, row in frame.iterrows())
                    for method in methods:
                        pred, sd, r, fit_s, predict_s = estimates(prior, method, fit, cal, test)
                        direct_source = method in ("source_only", "source_assisted")
                        used_target_fit = 0 if method in ("persistence", "source_only") else len(fit)
                        costs.append({
                            **ctx, "method": method, "source_training_labels": len(source) if direct_source else 0,
                            "target_training_labels": used_target_fit, "target_calibration_labels": len(cal),
                            "fit_seconds": fit_s, "predict_and_calibrate_seconds": predict_s,
                        })
                        prediction.append(pd.DataFrame({
                            **ctx, "method": method, "specimen": test.index, "condition": test.condition.to_numpy(),
                            "actual_pp": test[Y].to_numpy(), "prediction_pp": pred, "lower_pp": pred - r, "upper_pp": pred + r,
                            "native_lower_pp": pred - Z * sd, "native_upper_pp": pred + Z * sd,
                            "origin_inside_source_range": test.origin_retention_pp.between(
                                source.origin_retention_pp.min(), source.origin_retention_pp.max()).to_numpy(),
                        }))
    preds = pd.concat(prediction, ignore_index=True)
    results = []
    for (direction, draw, budget, method), group in preds.groupby(["direction", "draw", "budget", "method"]):
        y, p = group.actual_pp.to_numpy(), group.prediction_pp.to_numpy()
        errors = (group.actual_pp - group.prediction_pp).abs().groupby(group.condition).mean()
        results.append({
            "direction": direction, "draw": draw, "budget": budget, "method": method,
            **points(y, p), "macro_condition_mae_pp": errors.mean(),
            **band(y, group.lower_pp, group.upper_pp),
            **{f"native_{k}": v for k, v in band(y, group.native_lower_pp, group.native_upper_pp).items()},
        })
    curves = pd.DataFrame(results)
    pairs = curves.pivot(index=["direction", "draw", "budget"], columns="method",
                         values=["mae_pp", "macro_condition_mae_pp"]).reset_index()
    gains = pairs[["direction", "draw", "budget"]].copy()
    gains.columns = gains.columns.get_level_values(0)
    for measure in ("mae_pp", "macro_condition_mae_pp"):
        gains[f"assist_minus_target_shrunk_{measure}"] = (
            pairs[(measure, "source_assisted")] - pairs[(measure, "target_shrunk")])
        gains[f"assist_minus_target_linear_{measure}"] = (
            pairs[(measure, "source_assisted")] - pairs[(measure, "target_linear")])
        gains[f"source_only_minus_persistence_{measure}"] = (
            pairs[(measure, "source_only")] - pairs[(measure, "persistence")])
    tables = {"reuse_predictions": preds, "reuse_manifest": pd.DataFrame(manifests),
              "reuse_costs": pd.DataFrame(costs), "reuse_learning": curves,
              "reuse_deltas": gains, "reuse_source_models": pd.DataFrame(source_receipts)}
    for name, result in tables.items():
        result.to_csv(out / f"{name}.csv", index=False)
