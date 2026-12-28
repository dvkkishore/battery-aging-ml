import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import workflow
from Implementation.Limited_Data_Evaluation.common import Y
from Implementation.Test_Shortening.shadow_decisions import POLICIES
from Data.Validation.verify_receipt import check_sources
from policy import Population, replay


class JointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = Path(os.environ.get("C05F_WORKSPACE", HERE.parents[2]))
        cls.out = Path(os.environ.get("C05F_RESULTS", HERE.parents[2] / "Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening"))
        cls.source = cls.workspace / "Results/Tables/Limited_Data_Evaluation"
        cls.cells = pd.read_csv(cls.workspace / "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv").set_index("specimen")
        cls.forecast = cls.read("forecast_metrics")
        cls.policies = cls.read("risk_savings")
        cls.cal = cls.read("fold_calibration")
        cls.label = cls.read("reference_labels")

    @classmethod
    def read(cls, name):
        paths = tuple(cls.out.glob(f"{name}.csv*"))
        if len(paths) != 1:
            raise ValueError(f"Expected one artifact for {name}, got {paths}")
        return pd.read_csv(paths[0])

    def test_exact_c05a_forecasts_roles_and_source_hashes(self):
        workflow.reconcile(self.read("clean_forecasts"), pd.read_csv(self.source / "learning_predictions.csv"))
        receipt = json.loads((self.out / "reconciliation.json").read_text())
        self.assertEqual(receipt["clean_records_matched"], 228*3*8*5)
        expected = json.loads((self.out / "source_hashes.json").read_text())
        check_sources(self.workspace, expected, set(workflow.SOURCES))
        manifest = pd.read_csv(self.source / "learning_split_manifest.csv")
        for _, group in manifest.groupby(["fold", "draw", "budget"]):
            self.assertTrue(group.groupby("condition").role.nunique().eq(1).all())
            self.assertEqual(group.specimen.nunique(), len(group))

    def test_all_original_stress_levels_and_feature_arms(self):
        from Implementation.Measurement_Robustness.measurement_errors import ARMS, LABEL_SCENARIOS, SCENARIOS
        expected = {(name, level) for name, (levels, _, _) in SCENARIOS.items() for level in levels}
        label_expected = {(name, level) for name, (levels, _, _) in LABEL_SCENARIOS.items() for level in levels}
        for (_, _, _), group in self.forecast.loc[self.forecast.category.eq("input")].groupby(
            ["budget", "draw", "model"]
        ):
            self.assertEqual(set(zip(group.scenario, group.level)), expected)
        for _, group in self.label.groupby(["budget", "draw", "model", "rule"]):
            self.assertEqual(set(zip(group.scenario, group.level)), label_expected)
        clean_gp = self.forecast.loc[self.forecast.model.eq("gaussian_process") & self.forecast.profile.eq("clean")]
        self.assertEqual(set(clean_gp.arm), set(ARMS))

    def test_action_and_risk_equivalent_to_all_original_c05d_rules(self):
        original = pd.read_csv(self.workspace / "Results/Tables/Test_Shortening/risk_savings.csv")
        frozen = pd.read_csv(self.workspace / "Results/Tables/Test_Shortening/heldout_forecasts.csv")
        pop = Population.from_cells(self.cells, Y)
        for name, (model, rule) in POLICIES.items():
            cell_rows = frozen.loc[frozen.model.eq(model)].set_index("specimen").loc[self.cells.index]
            pred = cell_rows.prediction_pp.to_numpy()
            rad = cell_rows.upper_pp.to_numpy() - pred
            actual = pd.DataFrame(replay(pop, pred, rad, rule))
            for scenario, fields in [
                ("all_unobserved_nonadverse", ("false_observed", "condition_upper95_observed")),
                ("all_unobserved_adverse", ("false_missing_adverse", "condition_upper95_missing_adverse")),
            ]:
                truth = original.loc[original.policy.eq(name) & original.missing_outcome_scenario.eq(scenario)]
                k = ["threshold_pp", "guard_pp"]
                truth, result = truth.set_index(k).sort_index(), actual.set_index(k).sort_index()
                pd.testing.assert_index_equal(truth.index, result.index, exact=False)
                for a, b in (("shorten_cells", "shorten_cells"), ("abstention_fraction", "abstention_fraction"),
                             ("false_clearances", fields[0]), ("condition_upper95_per_clearance_group", fields[1]),
                             ("planned_exposure_days_proxy", "planned_exposure_days_proxy"),
                             ("observed_exposure_days_proxy", "observed_exposure_days_proxy")):
                    np.testing.assert_allclose(truth[a], result[b], rtol=0, atol=1e-10)

    def test_finite_rank_and_unbounded_bands_continue(self):
        np.testing.assert_array_equal(self.cal.finite, self.cal.usable_cal_n >= 9)
        self.assertTrue((self.cal.usable_cal_n <= self.cal.nominal_cal_n).all())
        bounds = self.policies.loc[self.policies.rule.eq("bound")]
        self.assertTrue(bounds.loc[bounds.budget.lt(30), "shorten_cells"].eq(0).all())
        self.assertTrue(bounds.loc[bounds.budget.lt(30), "abstain_cells"].eq(228).all())
        clean = self.cal.loc[self.cal.calibration.eq("locked_clean")]
        nominal = {12: 4, 20: 7, 30: 10, 40: 13, 50: 16}
        np.testing.assert_array_equal(clean.usable_cal_n, clean.budget.map(nominal))
        self.assertTrue(self.cal.loc[self.cal.calibration.eq("matched_outage") & self.cal.budget.eq(30),
                                     "finite"].eq(False).any())

    def test_outage_same_forecast_and_required_input_abstention(self):
        keys = ["budget", "draw", "model", "arm"]
        original = self.forecast.loc[self.forecast.profile.eq("outage_joint")].set_index(keys).sort_index()
        matched = self.forecast.loc[self.forecast.profile.eq("outage_joint_recalibrated")].set_index(keys).sort_index()
        self.assertTrue(original.forecast_fraction.lt(1).all())
        for col in ("forecast_fraction", "mae_pp", "rmse_pp", "bias_pp", "shift_p90_pp"):
            np.testing.assert_array_equal(original[col], matched[col])
        sample = self.read("example_actions")
        self.assertTrue(sample.loc[sample.prediction_pp.isna(), "action"].eq("abstain").all())
        self.assertTrue(sample.loc[np.isinf(sample.lower_pp), "action"].eq("abstain").all())
        self.assertFalse(sample.loc[sample.action.eq("shorten"), "lower_pp"].isna().any())

    def test_policy_conservation_and_guards(self):
        rows = self.policies
        self.assertTrue(rows.eligible_cells.eq(228).all())
        self.assertTrue(rows.missing_outcomes.eq(3).all())
        self.assertTrue(rows.continue_physical_cells.add(rows.shorten_cells).eq(228).all())
        self.assertTrue(rows.planned_exposure_days_proxy.eq(21*rows.shorten_cells).all())
        self.assertTrue(rows.false_missing_adverse.eq(rows.false_observed + rows.missing_among_shortened).all())
        self.assertTrue(rows.loc[rows.shorten_cells.eq(0), "condition_upper95_missing_adverse"].isna().all())
        indices = ["budget", "draw", "model", "arm", "profile", "threshold_pp"]
        wide = rows.loc[rows.rule.eq("bound")].pivot(index=indices, columns="guard_pp", values="shorten_cells")
        self.assertTrue((np.diff(wide.to_numpy(), axis=1) <= 0).all())

    def test_reference_errors_preserve_actions(self):
        keys = ["budget", "draw", "model", "arm", "rule", "threshold_pp", "guard_pp"]
        combined = self.label.merge(self.policies.loc[self.policies.profile.eq("clean")],
                                    on=keys, suffixes=("", "_clean"), validate="many_to_one")
        self.assertEqual(len(combined), len(self.label))
        np.testing.assert_array_equal(combined.shorten_cells, combined.shorten_cells_clean)
        np.testing.assert_array_equal(combined.false_observed, combined.false_observed_clean)
        gain = self.label.loc[self.label.scenario.eq("reference_common_gain")]
        self.assertLess(gain.shift_p90_pp.max(), 1e-10)

    def test_plot_output(self):
        replay = os.environ.get("C05F_RESULTS")
        figures = Path(replay) if replay else self.workspace / "Results/Figures/Test_Shortening/Joint_Forecasting_and_Shortening"
        for name in ("learning_measurement_calibration", "measurement_sensitivity", "risk_savings"):
            self.assertEqual((figures / f"{name}.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
