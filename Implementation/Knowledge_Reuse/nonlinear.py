"""Fit constrained nonlinear challengers on the original C05A roles."""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reuse import SEED, Y, band, calibrated, points


REF = ["baseline_ah", "origin_age_days", "origin_retention_pp"]
METHODS = ("random_forest", "gradient_boosting", "tiny_mlp")


def build(method, seed):
    if method == "random_forest":
        return RandomForestRegressor(n_estimators=32, max_depth=3, min_samples_leaf=3,
                                     max_features=1.0, random_state=seed, n_jobs=1)
    if method == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=32, learning_rate=.05, max_depth=1, min_samples_leaf=3,
                                         loss="squared_error", random_state=seed)
    if method == "tiny_mlp":
        mlp = MLPRegressor(hidden_layer_sizes=(4, 2), solver="lbfgs", alpha=.50,
                           max_iter=500, max_fun=1800, random_state=seed)
        return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), mlp), transformer=StandardScaler())
    raise ValueError(method)


def run(workspace, kit, out):
    root = workspace / "Results/Tables/Limited_Data_Evaluation"
    original = pd.read_csv(root / "learning_split_manifest.csv")
    costs, rows = [], []
    for (fold, draw, budget), block in original.groupby(["fold", "draw", "budget"]):
        fit, cal, test = (kit.loc[block.loc[block.role.eq(role), "specimen"]]
                          for role in ("fit", "calibration", "assessment"))
        methods = METHODS if budget == 50 else METHODS[:2]
        for method in methods:
            estimator = build(method, SEED + 100 * fold + draw)
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(fit[REF], fit[Y])
            fit_s = time.perf_counter() - started
            started = time.perf_counter()
            p = estimator.predict(test[REF])
            r = calibrated(cal[Y].to_numpy() - estimator.predict(cal[REF]))
            evaluation_s = time.perf_counter() - started
            ctx = {"fold": fold, "draw": draw, "budget": budget, "method": method}
            costs.append({
                **ctx, "target_training_labels": len(fit), "target_calibration_labels": len(cal),
                "fit_seconds": fit_s, "predict_and_calibrate_seconds": evaluation_s,
                "convergence_warnings": sum(issubclass(m.category, ConvergenceWarning) for m in messages),
            })
            rows.append(pd.DataFrame({
                **ctx, "specimen": test.index, "condition": test.condition.to_numpy(),
                "actual_pp": test[Y].to_numpy(), "prediction_pp": p, "lower_pp": p - r, "upper_pp": p + r,
            }))
    preds = pd.concat(rows, ignore_index=True)
    curves = []
    for (budget, draw, method), group in preds.groupby(["budget", "draw", "method"]):
        curves.append({
            "budget": budget, "draw": draw, "method": method, "origin": "C05E_repeated_roles",
            **points(group.actual_pp.to_numpy(), group.prediction_pp.to_numpy()),
            **band(group.actual_pp, group.lower_pp, group.upper_pp),
        })
    existing = pd.read_csv(root / "learning_curves.csv").rename(columns={"model": "method"})
    keep = ["budget", "draw", "method", "n_scored", "mae_pp", "rmse_pp", "bias_pp", "interval_n", "coverage", "width_pp"]
    curves = pd.concat([pd.DataFrame(curves), existing[keep].assign(origin="C05A_reference_receipt")], ignore_index=True)
    reference = curves.loc[curves.method.eq("linear_regression"), ["budget", "draw", "mae_pp"]].rename(
        columns={"mae_pp": "reference_linear_mae_pp"})
    curves = curves.merge(reference, on=["budget", "draw"], validate="many_to_one")
    curves["delta_mae_vs_reference_linear_pp"] = curves.mae_pp - curves.reference_linear_mae_pp
    preds.to_csv(out / "nonlinear_predictions.csv", index=False)
    curves.to_csv(out / "nonlinear_learning.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "nonlinear_costs.csv", index=False)
