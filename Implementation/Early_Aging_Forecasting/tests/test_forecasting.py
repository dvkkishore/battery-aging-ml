"""Integration and leakage regression checks using the pinned KIT release."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Data.Preprocessing.prepare_kit import (DAY, FEATURE_SETS, FIRST_MANUAL_INDEX, FOLLOWUP_TOLERANCE, HORIZON,
                     ORIGIN_DAY, ORIGIN_TOLERANCE, iter_kit, kit_payload, make_example)
from fit_forecasts import REGIMES, baseline_predictions, make_manifest


class PocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = ROOT.parents[1]
        replay = os.environ.get("KIT_POC_OUTPUT")
        prepared = Path(replay) / "prepared" if replay else project / "Data/Preprocessing/Early_Aging_Forecasting"
        results = Path(replay) / "results" if replay else project / "Results/Tables/Early_Aging_Forecasting"
        cls.archive = Path(os.environ.get("KIT_POC_ARCHIVE", project / "Data/Acquisition/raw/kit-results.bagit"))
        cls.eligibility = pd.read_csv(prepared / "eligibility.csv")
        cls.examples = cls.eligibility.loc[cls.eligibility.status.eq("scored")].set_index("specimen")
        cls.manifest = pd.read_csv(results / "split_manifest.csv", dtype={"inner_fold": "Int64"})
        cls.predictions = pd.read_csv(results / "predictions.csv")
        cls.metrics = pd.read_csv(results / "metrics.csv")
        cls.interval_metrics = pd.read_csv(results / "interval_metrics.csv")

    def test_pinned_cohort_and_target(self):
        e = self.examples
        self.assertEqual(len(self.eligibility), 228)
        self.assertEqual(len(e), 225)
        self.assertEqual(e.condition.nunique(), 76)
        self.assertEqual(self.eligibility.status.eq("no_comparable_followup_in_window").sum(), 3)
        self.assertTrue(((e.cutoff_s - e.baseline_s) / DAY - ORIGIN_DAY).abs().le(ORIGIN_TOLERANCE).all())
        self.assertTrue(((e.followup_s - e.cutoff_s) / DAY - HORIZON).abs().le(FOLLOWUP_TOLERANCE).all())
        self.assertTrue(e.followup_checkup.lt(FIRST_MANUAL_INDEX).all())
        self.assertTrue(e.prefix_source_max_s.le(e.cutoff_s).all())
        np.testing.assert_allclose(e.target_retention_pp, 100 * e.followup_ah / e.baseline_ah)

    def test_dropping_all_future_rows_preserves_inputs(self):
        if not self.archive.exists():
            self.skipTest("local KIT processed archive required")
        with kit_payload(self.archive) as source:
            for specimen in ("P001_1", "P017_1", "P065_1"):
                with self.subTest(specimen=specimen):
                    _, raw = next(iter_kit(source, "eoc", specimen))
                    example = self.examples.loc[specimen]
                    full = make_example(raw, example.nominal_temp_c)
                    truncated = make_example(raw.loc[raw.timestamp_s.le(example.cutoff_s)], example.nominal_temp_c)
                    self.assertEqual(full["status"], "scored")
                    self.assertEqual(truncated["status"], "no_comparable_followup_in_window")
                    for feature in FEATURE_SETS["reference"][0] + ["log1p_operating_discharge_ah",
                                                                   "operating_temp_offset_c"]:
                        np.testing.assert_equal(full[feature], truncated[feature])

    def test_split_reproducibility_and_disjoint_roles(self):
        rebuilt = make_manifest(self.eligibility)
        pd.testing.assert_frame_equal(rebuilt, self.manifest)
        for (regime, outer), part in self.manifest.groupby(["regime", "outer_fold"]):
            with self.subTest(regime=regime, fold=outer):
                self.assertEqual(len(part), 228)
                self.assertFalse(part.specimen.duplicated().any())
                fit = part.loc[part.role.eq("fit")]
                self.assertEqual(fit.inner_fold.nunique(), REGIMES[regime][1])
                self.assertTrue(part.loc[~part.role.eq("fit"), "inner_fold"].isna().all())
                if regime == "condition":
                    self.assertTrue(part.groupby("condition").role.nunique().eq(1).all())
                    self.assertTrue(fit.groupby("condition").inner_fold.nunique().eq(1).all())
        test = self.manifest.loc[self.manifest.role.eq("test")]
        self.assertTrue(test.groupby(["regime", "specimen"]).size().eq(1).all())

    def test_paired_predictions_and_baseline_formula(self):
        p = self.predictions
        self.assertEqual(len(p), 2 * 2 * 5 * len(self.examples))
        for (_, _, model), comparison in p.groupby(["regime", "input_arm", "model"]):
            self.assertFalse(comparison.specimen.duplicated().any())
            self.assertEqual(set(comparison.specimen), set(self.examples.index))
            matching = self.examples.loc[comparison.specimen]
            np.testing.assert_allclose(comparison.actual_pp, matching.target_retention_pp)
            if model in ("persistence", "linear_trend"):
                np.testing.assert_allclose(comparison.prediction_pp, baseline_predictions(matching, model))
        self.assertFalse(p.loc[p.regime.eq("condition"), "condition_in_fit"].any())
        self.assertTrue(p.lower_pp.le(p.prediction_pp).all())
        self.assertTrue(p.upper_pp.ge(p.prediction_pp).all())
        self.assertTrue(np.isfinite(p[["actual_pp", "prediction_pp", "lower_pp", "upper_pp"]]).all().all())
        self.assertTrue(p.loc[p.model.eq("gaussian_process"), "gp_lower_pp"].notna().all())

    def test_reported_metrics_match_predictions(self):
        for _, row in self.metrics.iterrows():
            p = self.predictions.loc[
                self.predictions.regime.eq(row.regime) & self.predictions.input_arm.eq(row.input_arm)
                & self.predictions.model.eq(row.model)
            ]
            errors = p.prediction_pp - p.actual_pp
            np.testing.assert_allclose(
                [row.mae_pp, row.rmse_pp, row.bias_pp],
                [errors.abs().mean(), np.sqrt(errors.pow(2).mean()), errors.mean()],
            )
        self.assertEqual(len(self.interval_metrics), 24)


if __name__ == "__main__":
    unittest.main()
