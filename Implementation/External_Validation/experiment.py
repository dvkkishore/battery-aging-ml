"""Matched model configuration reuse versus grouped target-only selection."""

import time

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from Data.Preprocessing.prepare_external import FEATURES, REF, Y


ALLOCATIONS = {12: (8, 4), 20: (13, 7), 30: (20, 10), 40: (27, 13), 50: (34, 16)}
SEED = 20261217
DRAWS = 4
ASSESSMENT_FOLDS = 4
Z = ndtri(.95)
CONFIG = {
    "persistence": ("persistence", "reference", None),
    "lr": ("lr", "reference", None),
    "ridge_1": ("ridge", "reference", 1.),
    "gp_full": ("gp", "augmented", (2.5, .15)),
    "lr_full": ("lr", "augmented", None),
    "ridge_01": ("ridge", "reference", .1),
    "ridge_10": ("ridge", "reference", 10.),
    "gp_ref": ("gp", "reference", (2.5, .15)),
    "gp_short": ("gp", "augmented", (.6, .15)),
    "gp_long": ("gp", "augmented", (8., .15)),
}
A = tuple(CONFIG)[:4]
EXTRA = {
    "kit": {"gp_protocol": FEATURES["kit"][:-2], "gp_measured": FEATURES["kit"][-2:]},
    "stroebl_calendar": {"gp_protocol": FEATURES["stroebl_calendar"][:2],
                         "gp_measured": FEATURES["stroebl_calendar"][2:]},
    "isu_weekly": {"gp_qv_mid": ("qv_mid_pp",), "gp_qv_high": ("qv_high_pp",)},
    "isu_short": {"gp_qv_mid": ("qv_mid_pp",), "gp_qv_high": ("qv_high_pp",)},
    "bahrke_calendar": {"gp_temp": ("nominal_temp_c",), "gp_soc": ("storage_soc_pct",)},
}


def condition_folds(cells):
    # Assign whole scientific treatments, irrespective of label availability.
    groups = sorted(cells.condition.unique())
    return {g: i % min(ASSESSMENT_FOLDS, len(groups)) for i, g in
            enumerate(np.random.default_rng(SEED).permutation(groups))}


def roles(cells, dataset, regime, original):
    if dataset == "kit" and regime == "condition":
        for (fold, draw, cap), group in original.loc[original.draw.lt(DRAWS)].groupby(["fold", "draw", "budget"]):
            yield fold, draw, cap, {
                name: group.loc[group.role.eq(name), "specimen"].tolist()
                for name in ("fit", "calibration", "assessment")
            }, None
        return
    assignments = condition_folds(cells)
    if regime == "condition":
        panels = [(fold, cells.loc[cells.condition.map(assignments).eq(fold)]) for fold in sorted(set(assignments.values()))]
    else:
        # A fixed held replicate per scientifically identical condition with replication.
        eligible = cells.loc[cells.groupby("condition").specimen.transform("size").gt(1)]
        panels = [(fold, eligible.groupby("condition").sample(n=1, random_state=SEED + fold))
                  for fold in range(ASSESSMENT_FOLDS)] if not eligible.empty else []
    for fold, test in panels:
        absent = cells.drop(test.index)
        candidate = absent.loc[absent[Y].notna()]
        for draw in range(DRAWS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, draw]))
            representatives = rng.permutation([rng.choice(group.index.to_numpy()) for _, group in candidate.groupby("condition")])
            if regime == "condition":
                order = representatives
            else:
                # Prioritize distinct conditions, then fill remaining budget with other physical specimens.
                extra = rng.permutation(candidate.index.difference(representatives))
                order = np.concatenate((representatives, extra))
            fit, cal, used = [], [], set()
            for cap, (nfit, ncal) in ALLOCATIONS.items():
                # Prefer new calibration conditions. In specimen inference the fit and cal residual units are physical specimens.
                current_groups = set(candidate.loc[cal, "condition"])
                available = [value for value in order if value not in used]
                add_cal = []
                for value in available:
                    cond = candidate.at[value, "condition"]
                    if len(add_cal) < ncal - len(cal) and cond not in current_groups:
                        add_cal.append(value)
                        current_groups.add(cond)
                add_fit = [value for value in available if value not in add_cal][:nfit - len(fit)]
                reason = "insufficient_distinct_calibration_groups_or_development_cells" if (
                    len(fit) + len(add_fit) < nfit or len(cal) + len(add_cal) < ncal
                ) else None
                if reason is None:
                    fit.extend(add_fit)
                    cal.extend(add_cal)
                    used.update(add_fit + add_cal)
                yield fold, draw, cap, {"fit": fit[:], "calibration": cal[:],
                                       "assessment": test.index.tolist()}, reason


def transform(fit, fields):
    numeric = [col for col in fields if col not in ("age_mode", "profile_code")]
    categorical = [col for col in fields if col not in numeric]
    terms = [("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric)]
    if categorical:
        terms.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(terms).fit(fit)


class Fitted:
    def __init__(self, dataset, train):
        self.train = train
        self.dataset = dataset
        self.transformed = {}

    def predict(self, key, evaluate):
        kind, arm, parameter = CONFIG[key] if key in CONFIG else ("gp", key, (2.5,.15))
        if kind == "persistence":
            return evaluate.origin_retention_pp.to_numpy()
        if arm not in self.transformed:
            additions = FEATURES[self.dataset] if arm=="augmented" else EXTRA[self.dataset].get(arm, ())
            names = REF + additions
            pre = transform(self.train, names)
            self.transformed[arm] = pre, pre.transform(self.train)
        pre, x = self.transformed[arm]
        if kind == "lr":
            model = LinearRegression()
        elif kind == "ridge":
            model = Ridge(alpha=parameter)
        else:
            length, noise = parameter
            model = GaussianProcessRegressor(kernel=Matern(length, "fixed", nu=1.5) + WhiteKernel(noise, "fixed"),
                                             optimizer=None, normalize_y=True, alpha=1e-8)
        return model.fit(x, self.train[Y]).predict(pre.transform(evaluate))


def select(dataset, fit):
    groups = fit.condition.to_numpy()
    if len(set(groups)) < 4:
        return None, {}
    cv = GroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    errors = {name: [] for name in CONFIG}
    for train, assess in cv.split(fit, groups=groups):
        if len(train) < 3 or len(set(groups[train])) < 2:
            return None, {}
        inner = Fitted(dataset, fit.iloc[train])
        evaluation = fit.iloc[assess]
        for key in CONFIG:
            errors[key].append(pd.Series(np.abs(inner.predict(key, evaluation)-evaluation[Y].to_numpy()),
                                         index=evaluation.condition))
    scores = {key: pd.concat(vals).groupby(level=0).mean().mean() for key, vals in errors.items()}
    return min(scores, key=scores.get), scores


def bounds(cal, pred):
    maxima = pd.Series(np.abs(cal[Y].to_numpy()-pred), index=cal.index).groupby(cal.condition).max()
    rank = int(np.ceil((len(maxima) + 1)*.9))
    return (np.sort(maxima)[rank-1] if rank <= len(maxima) else np.inf), len(maxima)


def stress(frame, draw, fold):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 3021, draw, fold]))
    base = frame.baseline_ah.to_numpy()
    origin = base*frame.origin_retention_pp.to_numpy()/100
    noise = frame.assign(baseline_ah=base*(1+rng.normal(0, .001, len(frame))))
    noise["origin_retention_pp"] = 100*origin*(1+rng.normal(0, .001, len(frame)))/noise.baseline_ah
    sign = 2*(draw % 2)-1
    bias = frame.assign(origin_retention_pp=frame.origin_retention_pp*(1+sign*.0025))
    return [("clean", frame, np.ones(len(frame), dtype=bool)), ("capacity_noise_0.10pct", noise, np.ones(len(frame), dtype=bool)),
            ("origin_bias_0.25pct", bias, np.ones(len(frame), dtype=bool)),
            ("issue_loss_25pct", frame, rng.random(len(frame)) >= .25)]


def run(workspace, prepared, out):
    kit = pd.read_csv(workspace/"Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv", dtype={"profile_code":str})
    kit["dataset"] = "kit"
    kit["block"] = kit.board.astype(str)
    original = pd.read_csv(workspace/"Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv")
    all_cells = pd.concat([kit, pd.read_csv(prepared/"external_eligibility.csv")], ignore_index=True)
    predictions, choices, manifests, support, timing = [], [], [], [], []
    for dataset, cohort in all_cells.groupby("dataset"):
        if dataset == "stroebl_cycle":
            continue
        cells = cohort.loc[cohort.origin_retention_pp.notna()
                           & cohort.status.ne("excluded_by_publisher_roster")].set_index("specimen", drop=False)
        for regime in ("condition", "specimen"):
            for fold, draw, cap, ids, reason in roles(cells, dataset, regime, original):
                ctx = dict(dataset=dataset, regime=regime, fold=fold, draw=draw, cap=cap)
                for name, members in ids.items():
                    if reason is None:
                        manifests.extend(dict(**ctx, role=name, specimen=i, condition=cells.at[i,"condition"]) for i in members)
                support.append(dict(**ctx, supported=reason is None, reason=reason or "", assessment_n=len(ids["assessment"])))
                if reason:
                    continue
                fit, cal, test = [cells.loc[ids[role]] for role in ("fit", "calibration", "assessment")]
                if set(fit.index)&set(cal.index) or set(fit.index)&set(test.index) or set(cal.index)&set(test.index):
                    raise ValueError(f"Role leakage {ctx}")
                if regime == "condition" and (
                    set(fit.condition)&set(cal.condition) or set(fit.condition)&set(test.condition)
                    or set(cal.condition)&set(test.condition)
                ):
                    raise ValueError(f"Condition leakage {ctx}")
                start = time.perf_counter()
                chosen, losses = select(dataset, fit)
                timing.append(dict(**ctx, procedure="B_selection", seconds=time.perf_counter()-start))
                for key, loss in losses.items():
                    choices.append(dict(**ctx, candidate=key, inner_macro_mae_pp=loss, selected=key==chosen))
                conditions = set(fit.condition)
                edits = stress(test, draw, fold)
                stack = pd.concat([cal]+[frame for _,frame,_ in edits], ignore_index=True)
                outer = Fitted(dataset, fit)
                for key in dict.fromkeys((*A, "gp_ref", "lr_full", *EXTRA[dataset], chosen)):
                    if key is None:
                        continue
                    start = time.perf_counter()
                    values = outer.predict(key, stack)
                    timing.append(dict(**ctx, procedure=key, seconds=time.perf_counter()-start))
                    radius, units = bounds(cal, values[:len(cal)])
                    held = values[len(cal):].reshape(len(edits), len(test))
                    labels = ([f"A_{key}"] if key in A else [f"ablation_{key}"]) + (["B_selected"] if key==chosen else [])
                    for (scenario, _, valid), raw in zip(edits, held):
                        pred = np.where(valid, raw, np.nan)
                        for label in labels:
                            predictions.append(pd.DataFrame(dict(**ctx, method=label, config=key, scenario=scenario,
                                specimen=test.index, condition=test.condition.to_numpy(), in_fit_condition=test.condition.isin(conditions).to_numpy(),
                                actual_pp=test[Y].to_numpy(), nominal_horizon_days={"kit":21,"stroebl_calendar":42,
                                    "isu_weekly":7.7,"isu_short":4.6,"bahrke_calendar":60}[dataset],
                                followup_days=test.followup_days.to_numpy(), prediction_pp=pred,
                                low_pp=pred-radius, high_pp=pred+radius, calibration_groups=units)))
        print(f"C06C completed forecasting: {dataset}", flush=True)
    tables = {"split_manifest":pd.DataFrame(manifests), "budget_support":pd.DataFrame(support),
              "selection":pd.DataFrame(choices), "timings":pd.DataFrame(timing)}
    for name,value in tables.items():
        value.to_csv(out/f"{name}.csv", index=False)
    return pd.concat(predictions, ignore_index=True)
