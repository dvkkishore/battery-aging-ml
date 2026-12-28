"""Verify C05 split, measurement and decision invariants using observed receipts."""

import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Data.Validation.verify_receipt import check_sources
from Implementation.Test_Shortening.shadow_decisions import actions, upper95
from learning import BUDGETS, DRAWS
from Implementation.External_Validation.sodium_forecasting import CID, CONTRACTS


class C05Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay = os.environ.get("C05_RESULTS")
        tables = ROOT.parents[1] / "Results/Tables"
        cls.replay = Path(replay) if replay else None
        cls.out = cls.replay or tables / "Limited_Data_Evaluation"
        cls.figures = ROOT.parents[1] / "Results/Figures"
        cls.measurements = Path(replay) if replay else tables / "Measurement_Robustness"
        cls.shortening = Path(replay) if replay else tables / "Test_Shortening"
        cls.sodium = Path(replay) if replay else tables / "External_Validation/Sodium_Ion_Forecasting"

    @classmethod
    def csv(cls, name):
        if cls.replay:
            return pd.read_csv(cls.replay / f"{name}.csv")
        table_paths = {
            "a_manifest": cls.out / "learning_split_manifest.csv",
            "a_learning_curves": cls.out / "learning_curves.csv",
            "b_klick_eligibility": cls.sodium / "sodium_ion_eligibility.csv",
            "b_split_manifest": cls.sodium / "sodium_ion_split_manifest.csv",
            "b_by_protocol": cls.sodium / "sodium_ion_protocol_metrics.csv",
            "c_inputs_sensitivity": cls.measurements / "inputs_sensitivity.csv",
            "c_labels_sensitivity": cls.measurements / "labels_sensitivity.csv",
            "d_shadow_actions": cls.shortening / "shadow_actions.csv",
            "d_risk_savings": cls.shortening / "risk_savings.csv",
        }
        return pd.read_csv(table_paths[name])

    def test_pinned_inputs_read_in_place(self):
        hashes = json.loads((self.out / "source_hashes.json").read_text(encoding="utf-8"))
        check_sources(Path(os.environ.get("C05_WORKSPACE", ROOT.parents[1])), hashes)

    def test_learning_budget_reservations_and_nested_groups(self):
        roles = self.csv("a_manifest")
        n = {budget: (fit, cal) for budget, fit, cal in BUDGETS}
        self.assertEqual(roles.draw.nunique(), DRAWS)
        for (_, _), group in roles.groupby(["fold", "draw"]):
            previous = set()
            held = None
            for budget, step in group.groupby("budget"):
                dev = step[step.role.ne("assessment")]
                assessment = step[step.role.eq("assessment")]
                self.assertEqual(len(dev), budget)
                self.assertEqual(dev.condition.nunique(), budget)
                self.assertEqual((dev.role.eq("fit").sum(), dev.role.eq("calibration").sum()), n[budget])
                self.assertTrue(set(dev.condition).isdisjoint(assessment.condition))
                current = set(zip(dev.role, dev.specimen))
                self.assertTrue(previous <= current)
                previous = current
                held = set(assessment.specimen) if held is None else held
                self.assertEqual(held, set(assessment.specimen))

    def test_learning_common_outcomes_and_calibration_floor(self):
        scores = self.csv("a_learning_curves")
        self.assertTrue(scores.n_scored.eq(225).all())
        self.assertTrue(scores.loc[scores.budget.le(20), "interval_n"].eq(0).all())
        self.assertTrue(scores.loc[scores.budget.ge(30), "interval_n"].eq(225).all())
        self.assertTrue(scores.loc[scores.model.eq("gaussian_process"), "native_interval_n"].eq(225).all())

    def test_klick_provenance_and_protocol_holdouts(self):
        roster = self.csv("b_klick_eligibility")
        self.assertEqual(len(roster), 79)
        self.assertEqual(set(roster.loc[roster.cid_documented, "specimen"]), CID)
        for mode, (_, _, horizon, tolerance, _) in CONTRACTS.items():
            observed = roster.loc[roster["mode"].eq(mode)]
            observed = observed.loc[observed.endpoint_status.eq("observed")]
            self.assertTrue(observed.actual_horizon_days.sub(horizon).abs().le(tolerance).all())
        roles = self.csv("b_split_manifest")
        for (protocol, held), group in roles.groupby(["protocol", "held_condition"]):
            self.assertTrue(group.loc[group.role.eq("assessment"), "condition"].eq(held).all())
            self.assertFalse(group.loc[group.role.eq("proper_fit"), "condition"].eq(held).any())
            self.assertTrue(group.specimen.isin(roster.loc[roster["mode"].eq(protocol), "specimen"]).all())
        metrics = self.csv("b_by_protocol")
        self.assertEqual(set(metrics.loc[metrics.protocol.ne("cycling"), "model"]), {"persistence"})

    def test_perturbations_keep_labels_isolated_and_respect_cancellation(self):
        c = self.csv("c_inputs_sensitivity")
        scored = c[c.scenario.ne("latest_reference_missing")]
        self.assertTrue(scored.n_scored.eq(225).all())
        self.assertTrue(scored.threshold_95_label_flips.eq(0).all())
        t = c[c.scenario.str.startswith("thermal") & c.model.eq("linear_regression")]
        self.assertTrue(t.shift_p90_pp.lt(1e-10).all())
        full_drop = c[c.scenario.eq("latest_reference_missing") & c.level.eq(1)]
        self.assertTrue(full_drop.forecast_fraction.eq(0).all())
        label = self.csv("c_labels_sensitivity")
        common = label[label.scenario.eq("reference_common_gain")]
        self.assertTrue(common.shift_p90_pp.lt(1e-10).all())
        self.assertTrue(label.forecast_fraction.eq(1).all())

    def test_shadow_rules_do_not_use_outcome_labels(self):
        raw = self.csv("d_shadow_actions")
        subset = raw.loc[raw.policy.eq("gpr_lower_bound") & raw.threshold_pp.eq(95) & raw.guard_pp.eq(.5)]
        actual = actions(subset.drop(columns="actual_pp"), "bound", 95, .5)
        np.testing.assert_array_equal(actual, subset.action)
        self.assertEqual(len(subset), 228)
        self.assertEqual(subset.actual_pp.isna().sum(), 3)

    def test_risk_denominators_and_counterfactual(self):
        rows = self.csv("d_risk_savings")
        cont = rows.loc[rows.policy.eq("physical_continuation")]
        self.assertTrue(cont.shorten_cells.eq(0).all())
        self.assertTrue(cont.planned_exposure_days_proxy.eq(0).all())
        with_clear = rows.loc[rows.shorten_cells.gt(0)]
        np.testing.assert_allclose(with_clear.false_per_clearance, with_clear.false_clearances / with_clear.shorten_cells)
        worst = rows.loc[rows.missing_outcome_scenario.eq("all_unobserved_adverse")]
        self.assertTrue(worst.false_clearances.eq(worst.observed_false_clearances + worst.missing_among_shortened).all())
        self.assertAlmostEqual(upper95(0, 20), 1 - .05 ** (1 / 20))
        self.assertTrue((worst.condition_upper95_per_eligible_group >= worst.condition_false_per_eligible_group).all())
        for name, group in (
            ("learning_curves.png", "Limited_Data_Evaluation"),
            ("measurement_sensitivity.png", "Measurement_Robustness"),
            ("measurement_groups.png", "Measurement_Robustness"),
            ("risk_savings.png", "Test_Shortening"),
        ):
            directory = self.replay or self.figures / group
            self.assertGreater((directory / name).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
