"""C05A. Matched nested development caps with separate held-out assessment."""

import numpy as np
import pandas as pd

from Implementation.Limited_Data_Evaluation.common import KIT_FULL, MODELS, REF, SEED, Y, interval, labeled, model_fit, point, predict, prediction_frame, radius


BUDGETS = ((12, 8, 4), (20, 13, 7), (30, 20, 10), (40, 27, 13), (50, 34, 16))
DRAWS = 8


def nested_roles(candidate, rng):
    groups = list(candidate.groupby("condition", sort=True))
    cells = [rng.choice(group.index.to_numpy()) for _, group in groups]
    permutation = rng.permutation(cells)
    previous_fit = previous_cal = cursor = 0
    fit, cal = [], []
    for budget, n_fit, n_cal in BUDGETS:
        increment = n_fit - previous_fit + n_cal - previous_cal
        if cursor + increment > len(permutation):
            continue
        fit.extend(permutation[cursor:cursor + n_fit - previous_fit])
        cal.extend(permutation[cursor + n_fit - previous_fit:cursor + increment])
        yield budget, list(fit), list(cal)
        cursor += increment
        previous_fit, previous_cal = n_fit, n_cal


def run(cells, outer, out):
    roles, results, predictions = [], [], []
    for fold, partition in outer.groupby("outer_fold"):
        evaluation = cells.loc[partition.loc[partition.role.eq("test"), "specimen"]]
        candidate = labeled(cells.loc[partition.loc[partition.role.ne("test"), "specimen"]])
        for draw in range(DRAWS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, draw]))
            for budget, fit_ids, cal_ids in nested_roles(candidate, rng):
                fit, cal = cells.loc[fit_ids], cells.loc[cal_ids]
                context = {"fold": fold, "draw": draw, "budget": budget}
                for role, frame in (("fit", fit), ("calibration", cal), ("assessment", evaluation)):
                    roles.extend({**context, "role": role, "specimen": cell, "condition": row.condition,
                                  "observable_outcome": pd.notna(row[Y])} for cell, row in frame.iterrows())
                for method in MODELS:
                    features = KIT_FULL if method == "gaussian_process" else REF
                    model = model_fit(method, fit, features)
                    pred, sd = predict(method, model, evaluation)
                    r, n = radius(cal, predict(method, model, cal)[0])
                    records = prediction_frame(evaluation, pred, sd, r, **context, model=method)
                    predictions.append(records)
                    results.append({
                        **context, "model": method, "fit_cells": len(fit), "calibration_cells": n,
                        "assessment_cells": len(evaluation), "finite_calibration": np.isfinite(r),
                        **point(records.actual_pp, pred), **interval(records.actual_pp, records.lower_pp, records.upper_pp),
                        **{f"native_{k}": v for k, v in interval(records.actual_pp, records.gp_lower_pp,
                                                                 records.gp_upper_pp).items()},
                    })
    pd.DataFrame(roles).to_csv(out / "a_manifest.csv", index=False)
    pd.DataFrame(results).to_csv(out / "a_folds.csv", index=False)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(out / "a_predictions.csv", index=False)
    by_draw = []
    for (budget, draw, model), data in predictions.groupby(["budget", "draw", "model"]):
        by_draw.append({"budget": budget, "draw": draw, "model": model,
                        **point(data.actual_pp, data.prediction_pp),
                        **interval(data.actual_pp, data.lower_pp, data.upper_pp),
                        **{f"native_{k}": v for k, v in interval(data.actual_pp, data.gp_lower_pp,
                                                                 data.gp_upper_pp).items()}})
    pd.DataFrame(by_draw).to_csv(out / "a_learning_curves.csv", index=False)
