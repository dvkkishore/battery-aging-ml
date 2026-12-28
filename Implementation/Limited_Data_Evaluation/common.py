"""Shared scoring and training for the independent C05 analyses."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


WORKSPACE = Path(__file__).resolve().parents[2]
SEED = 20261217
ALPHA = .10
Z = ndtri(1 - ALPHA / 2)
Y = "target_retention_pp"
MODELS = ("persistence", "linear_regression", "gaussian_process")
REF = ("baseline_ah", "origin_age_days", "origin_retention_pp")
KIT_DESIGN = ("nominal_temp_c", "storage_soc_pct", "charge_rate_c", "discharge_rate_c",
              "aging_v_min", "aging_v_max", "age_mode", "profile_code")
THROUGHPUT = ("log1p_operating_discharge_ah",)
THERMAL = ("operating_temp_offset_c",)
KIT_FULL = REF + KIT_DESIGN + THROUGHPUT + THERMAL
CATEGORICAL = {"age_mode", "profile_code", "schedule"}
GP_FIXED = (2.5, .15)


def load_kit(workspace):
    cells = pd.read_csv(workspace / "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv", dtype={"profile_code": str}).set_index("specimen")
    partitions = pd.read_csv(workspace / "Results/Tables/Early_Aging_Forecasting/split_manifest.csv")
    partitions = partitions.loc[partitions.regime.eq("condition")]
    tuning = pd.read_csv(workspace / "Results/Tables/Early_Aging_Forecasting/tuning.csv")
    tuning = tuning.loc[
        tuning.regime.eq("condition") & tuning.model.eq("gaussian_process")
        & tuning.input_arm.eq("conditions_exposure") & tuning.selected
    ].set_index("outer_fold")
    if len(cells) != 228 or cells.index.has_duplicates or cells[Y].notna().sum() != 225:
        raise ValueError("Unexpected C03 endpoint inventory")
    return cells, partitions, tuning


def split_rows(cells, manifest):
    return tuple(cells.loc[manifest.loc[manifest.role.eq(role), "specimen"]]
                 for role in ("fit", "calibration", "test"))


def labeled(rows):
    return rows.loc[rows[Y].notna()]


def model_fit(model, rows, features, parameters=GP_FIXED):
    if model == "persistence":
        return None
    numeric = [col for col in features if col not in CATEGORICAL]
    categories = [col for col in features if col in CATEGORICAL]
    transforms = []
    if numeric:
        numeric_steps = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        transforms.append(("numeric", numeric_steps, numeric))
    if categories:
        transforms.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories))
    if model == "linear_regression":
        estimator = LinearRegression()
    else:
        length, noise = parameters
        kernel = Matern(length, "fixed", nu=1.5) + WhiteKernel(noise, "fixed")
        estimator = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True, alpha=1e-8)
    return make_pipeline(ColumnTransformer(transforms), estimator).fit(rows, rows[Y])


def predict(model, estimator, frame):
    std = np.full(len(frame), np.nan)
    if not len(frame):
        return std.copy(), std
    if model == "persistence":
        pred = frame.origin_retention_pp.to_numpy()
    elif model == "gaussian_process":
        pred, std = estimator.predict(frame, return_std=True)
    else:
        pred = estimator.predict(frame)
    return pred, std


def radius(calibration, prediction, grouped=False):
    residual = pd.Series(np.abs(calibration[Y].to_numpy() - prediction), index=calibration.index)
    if grouped:
        residual = residual.groupby(calibration.condition).max()
    values = np.sort(residual.to_numpy())
    rank = int(np.ceil((len(values) + 1) * (1 - ALPHA)))
    return (float(values[rank - 1]) if rank <= len(values) else np.inf), len(values)


def point(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    keep = np.isfinite(actual) & np.isfinite(pred)
    e = pred[keep] - actual[keep]
    return {"n_scored": len(e), "mae_pp": np.abs(e).mean() if len(e) else np.nan,
            "rmse_pp": np.sqrt(np.square(e).mean()) if len(e) else np.nan,
            "bias_pp": e.mean() if len(e) else np.nan}


def interval(actual, lo, hi):
    actual, lo, hi = map(np.asarray, (actual, lo, hi))
    keep = np.isfinite(actual) & np.isfinite(lo) & np.isfinite(hi)
    if not keep.any():
        return {"interval_n": 0, "coverage": np.nan, "width_pp": np.nan, "interval_score_pp": np.nan}
    y, l, u = actual[keep], lo[keep], hi[keep]
    width = u - l
    score = width + (2 / ALPHA) * (np.maximum(l - y, 0) + np.maximum(y - u, 0))
    return {"interval_n": len(y), "coverage": ((l <= y) & (y <= u)).mean(),
            "width_pp": width.mean(), "interval_score_pp": score.mean()}


def prediction_frame(rows, pred, sd, r, **context):
    return pd.DataFrame({
        **context, "specimen": rows.index, "condition": rows.condition.to_numpy(),
        "actual_pp": rows[Y].to_numpy(), "prediction_pp": pred,
        "lower_pp": pred - r, "upper_pp": pred + r,
        "gp_lower_pp": pred - Z * sd, "gp_upper_pp": pred + Z * sd,
    })


def source_hashes(workspace, out):
    sources = (
        "Data/Preprocessing/Early_Aging_Forecasting/preparation.json", "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv",
        "Results/Tables/Early_Aging_Forecasting/split_manifest.csv", "Results/Tables/Early_Aging_Forecasting/tuning.csv",
        "Results/Tables/Early_Aging_Forecasting/predictions.csv", "Data/Validation/klick_reference.csv",
        "Data/Validation/klick_rt_reference.csv", "Results/Tables/Specimen_Allocation/f4_klick_feasibility.csv",
    )
    fingerprints = {}
    for source in sources:
        with (workspace / source).open("rb") as stream:
            fingerprints[source] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "source_hashes.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")
