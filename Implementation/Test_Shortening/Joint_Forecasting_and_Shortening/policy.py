"""Vectorized replay of C05D actions and missing-outcome bounds."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from Implementation.Test_Shortening.shadow_decisions import GUARDS, RISK_ALPHA, THRESHOLDS


@dataclass
class Population:
    y: np.ndarray
    condition_order: np.ndarray
    condition_starts: np.ndarray
    observed_days: np.ndarray

    @classmethod
    def from_cells(cls, cells, target):
        codes = cells.condition.to_numpy()
        order = np.argsort(codes, kind="stable")
        starts = np.r_[0, np.flatnonzero(codes[order][1:] != codes[order][:-1]) + 1]
        y = cells[target].to_numpy()
        return cls(y, order, starts, np.where(np.isfinite(y), cells.followup_days, 0.0))

    def grouped_events(self, flags):
        return np.logical_or.reduceat(flags[:, self.condition_order], self.condition_starts, axis=1).sum(axis=1)


BOUND_GRID = np.array([(threshold, guard) for threshold in THRESHOLDS for guard in GUARDS])
BASELINE_GRID = np.array([(threshold, 0.) for threshold in THRESHOLDS])


def classifications(pred, rad, rule, grid):
    threshold, guard = grid.T[:, :, None]
    valid = np.isfinite(pred)
    if rule == "physical":
        return np.zeros((len(grid), len(pred)), dtype=bool), np.zeros((len(grid), len(pred)), dtype=bool)
    if rule == "point":
        return valid & (pred >= threshold), np.broadcast_to(valid & (pred < threshold), (len(grid), len(pred)))
    lower, upper = pred - rad, pred + rad
    valid &= np.isfinite(lower) & np.isfinite(upper)
    return valid & (lower - guard >= threshold), valid & (upper < threshold)


def upper(k, n):
    k, n = np.broadcast_arrays(k, n)
    return np.where(n == 0, np.nan, np.where(k == n, 1., beta.ppf(1 - RISK_ALPHA, k + 1, n - k)))


def replay(population, pred, rad, rule):
    grid = BOUND_GRID if rule == "bound" else BASELINE_GRID
    y = population.y
    n_cells, n_groups = len(y), len(population.condition_starts)
    shorten, low = classifications(pred, rad, rule, grid)
    abstain = (~(shorten | low)).sum(axis=1) if rule != "physical" else np.zeros(len(grid), dtype=int)
    adverse = y < grid[:, 0, None]
    unknown = ~np.isfinite(y)
    n_clear = shorten.sum(axis=1)
    g_clear = population.grouped_events(shorten)
    n_unknown = (shorten & unknown).sum(axis=1)
    false_observed = shorten & adverse
    false_adverse = false_observed | (shorten & unknown)
    n_observed, n_adverse = false_observed.sum(axis=1), false_adverse.sum(axis=1)
    g_observed, g_adverse = (population.grouped_events(a) for a in (false_observed, false_adverse))
    support = np.where(n_clear, n_clear, np.nan)
    group_support = np.where(g_clear, g_clear, np.nan)
    observed_days = shorten @ population.observed_days
    safe_days = (shorten & ~adverse & ~unknown) @ population.observed_days
    return {
        "threshold_pp": grid[:, 0], "guard_pp": grid[:, 1], "eligible_cells": n_cells,
        "eligible_conditions": n_groups, "shorten_cells": n_clear, "shorten_fraction": n_clear / n_cells,
        "continue_low_cells": low.sum(axis=1), "abstain_cells": abstain,
        "continue_physical_cells": n_cells - n_clear, "abstention_fraction": abstain / n_cells,
        "missing_input_cells": 0 if rule == "physical" else (~np.isfinite(pred)).sum(),
        "unbounded_with_input_cells": (np.isfinite(pred) & ~np.isfinite(rad)).sum() if rule == "bound" else 0,
        "missing_outcomes": unknown.sum(), "missing_among_shortened": n_unknown,
        "adverse_observed_total": adverse.sum(axis=1),
        "false_observed": n_observed, "false_missing_adverse": n_adverse,
        "false_per_clearance_observed": n_observed / support, "false_per_clearance_missing_adverse": n_adverse / support,
        "false_per_eligible_observed": n_observed / n_cells, "false_per_eligible_missing_adverse": n_adverse / n_cells,
        "cell_upper95_observed": upper(n_observed, n_clear), "cell_upper95_missing_adverse": upper(n_adverse, n_clear),
        "cell_upper95_per_eligible_observed": upper(n_observed, n_cells),
        "cell_upper95_per_eligible_missing_adverse": upper(n_adverse, n_cells),
        "clearance_conditions": g_clear, "false_conditions_observed": g_observed,
        "false_conditions_missing_adverse": g_adverse,
        "condition_false_per_clearance_observed": g_observed / group_support,
        "condition_false_per_clearance_missing_adverse": g_adverse / group_support,
        "condition_upper95_observed": upper(g_observed, g_clear),
        "condition_upper95_missing_adverse": upper(g_adverse, g_clear),
        "condition_upper95_per_eligible_observed": upper(g_observed, n_groups),
        "condition_upper95_per_eligible_missing_adverse": upper(g_adverse, n_groups),
        "planned_exposure_days_proxy": 21 * n_clear, "observed_exposure_days_proxy": observed_days,
        "observed_correct_clearance_days_proxy": safe_days,
    }


def label_disagreement(y, edited, pred, rad, rule):
    """Keep decisions sealed and count both directions of reference classification changes."""
    grid = np.column_stack((THRESHOLDS, np.zeros(len(THRESHOLDS))))
    shorten, _ = classifications(pred, rad, rule, grid)
    threshold = grid[:, 0, None]
    paired = np.isfinite(y) & np.isfinite(edited)
    original_bad, shifted_bad = y < threshold, edited < threshold
    return {
        "threshold_pp": grid[:, 0], "guard_pp": grid[:, 1], "shorten_cells": shorten.sum(axis=1),
        "false_observed": (shorten & original_bad & paired).sum(axis=1),
        "false_under_perturbed_reference": (shorten & shifted_bad & paired).sum(axis=1),
        "shortened_label_flips": (shorten & (original_bad != shifted_bad) & paired).sum(axis=1),
        "all_label_flips": ((original_bad != shifted_bad) & paired).sum(axis=1),
    }
