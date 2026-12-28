import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import protocol_alignment as audit
import reuse
from Data.Validation.load_datasets import kit_payload
from Data.Validation.verify_receipt import check_sources


class C05E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = Path(os.environ.get("C05E_WORKSPACE", HERE.parents[1]))
        cls.results = Path(os.environ.get("C05E_RESULTS", HERE.parents[1] / "Results/Tables/Knowledge_Reuse"))
        cls.kit = pd.read_csv(cls.workspace / "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv").set_index("specimen")

    def table(self, name):
        return pd.read_csv(self.results / f"{name}.csv")

    def test_receipt_fingerprints(self):
        hashes = json.loads((self.results / "source_hashes.json").read_text(encoding="utf-8"))
        self.assertEqual(len(hashes), 8)
        source_hashes = {name: digest for name, digest in hashes.items() if not name.startswith("KIT_processed/")}
        check_sources(self.workspace, source_hashes)

    def test_pinned_kit_eoc(self):
        archive = Path(os.environ.get(
            "KIT_POC_ARCHIVE", self.workspace / "Data/Acquisition/raw/kit-results.bagit"
        ))
        if not archive.exists():
            self.skipTest("local KIT processed archive required")
        hashes = json.loads((self.results / "source_hashes.json").read_text(encoding="utf-8"))
        digest = next(value for name, value in hashes.items() if name.startswith("KIT_processed/"))
        with kit_payload(archive) as payload:
            self.assertEqual(audit.digest(payload / "cell_eocv2.zip"), digest)

    def test_cross_chemistry_gate_and_matched_timing(self):
        table = self.table("cross_chemistry_eligibility")
        observed = table.loc[table.status.eq("observed")]
        self.assertTrue(((observed.actual_horizon_days - observed.horizon_days).abs()
                         <= observed.horizon_tolerance_days).all())
        self.assertTrue(((observed.origin_age_days - observed.landmark_days).abs()
                         <= observed.landmark_tolerance_days).all())
        target = table.loc[table.dataset.eq("klick") & table.horizon_days.eq(21)]
        broad = target.loc[target.scope.eq("warm_screen") & target.status.eq("observed")]
        self.assertEqual(len(broad), 7)
        self.assertEqual(broad.condition.nunique(), 3)
        self.assertTrue(broad.charge_rate_c.eq(2).all() and broad.discharge_rate_c.eq(2).all())
        shared = target.loc[target.scope.eq("shared_1C_full_window")]
        self.assertEqual(len(shared), 6)
        self.assertFalse(shared.status.eq("observed").any())
        self.assertTrue(table.loc[~table.status.eq("observed"), "followup_retention_pp"].isna().all())
        gates = self.table("cross_chemistry_gates")
        self.assertEqual(len(gates), 3)
        self.assertTrue(gates.comparison.eq("defer").all())
        self.assertFalse(gates.passes_inventory_floor.any())

    def test_thermal_roles_are_nested_and_condition_disjoint(self):
        manifest = self.table("reuse_manifest")
        for (direction, _, _), series in manifest.groupby(["direction", "fold", "draw"]):
            expect = [0, 10] if direction == "warm_to_cold" else [25, 40]
            roster = self.kit.loc[self.kit.age_mode.eq("cycle") & self.kit.nominal_temp_c.isin(expect)]
            previous_fit, previous_cal = set(), set()
            for budget, nfit, ncal in reuse.BUDGETS:
                block = series.loc[series.budget.eq(budget)]
                fit, cal, test = (block.loc[block.role.eq(role)] for role in ("fit", "calibration", "assessment"))
                self.assertEqual((len(fit), len(cal), test.condition.nunique()), (nfit, ncal, 6))
                self.assertEqual(block.specimen.nunique(), len(block))
                self.assertEqual(block.loc[block.role.ne("assessment"), "condition"].nunique(), budget)
                self.assertTrue(set(fit.condition) | set(cal.condition) <= set(roster.condition) - set(test.condition))
                self.assertSetEqual(set(test.specimen), set(roster.index[roster.condition.isin(test.condition)]))
                self.assertTrue(previous_fit <= set(fit.specimen) and previous_cal <= set(cal.specimen))
                previous_fit, previous_cal = set(fit.specimen), set(cal.specimen)
                self.assertTrue(fit.observable_outcome.all() and cal.observable_outcome.all())

    def test_thermal_models_share_evaluation_and_calibration(self):
        predictions = self.table("reuse_predictions")
        curves = self.table("reuse_learning")
        costs = self.table("reuse_costs")
        self.assertEqual(len(curves), 2 * 8 * 4 * 6)
        self.assertTrue((curves.n_scored == curves.direction.map({"warm_to_cold": 70, "cold_to_warm": 71})).all())
        self.assertTrue(curves.loc[curves.budget.lt(18), "interval_n"].eq(0).all())
        largest = curves.loc[curves.budget.eq(18)]
        self.assertTrue(largest.interval_n.eq(largest.n_scored).all())
        self.assertTrue(curves.loc[curves.method.ne("target_gpr"), "native_interval_n"].eq(0).all())
        self.assertTrue(costs.loc[costs.method.eq("source_only"), "target_training_labels"].eq(0).all())
        self.assertTrue(costs.loc[costs.method.eq("source_assisted"), "source_training_labels"].ge(70).all())
        self.assertTrue(costs.groupby(["direction", "fold", "draw", "budget"]).target_calibration_labels.nunique().eq(1).all())
        for (_, _, _), block in predictions.groupby(["direction", "budget", "draw"]):
            self.assertTrue(block.groupby("specimen").method.nunique().eq(6).all())
            self.assertFalse(block.duplicated(["specimen", "method"]).any())

    def test_reported_transfer_deltas_are_paired(self):
        curves = self.table("reuse_learning").pivot(
            index=["direction", "budget", "draw"], columns="method", values="mae_pp")
        delta = self.table("reuse_deltas").set_index(curves.index.names).sort_index()
        observed = delta.assist_minus_target_shrunk_mae_pp.to_numpy()
        np.testing.assert_allclose(observed, curves.source_assisted - curves.target_shrunk)
        self.assertTrue((observed < 0).any() and (observed > 0).any())

    def test_nonlinear_receipts_reuse_the_original_roles(self):
        roles = pd.read_csv(self.workspace / "Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv")
        assessment = roles.loc[roles.role.eq("assessment")]
        predictions = self.table("nonlinear_predictions")
        for method, block in predictions.groupby("method"):
            expected = assessment.loc[assessment.budget.eq(50)] if method == "tiny_mlp" else assessment
            self.assertEqual(len(block), len(expected))
            keys = ["fold", "budget", "draw", "specimen", "condition"]
            pd.testing.assert_frame_equal(
                block[keys].sort_values(keys).reset_index(drop=True),
                expected[keys].sort_values(keys).reset_index(drop=True),
            )
        current = self.table("nonlinear_learning")
        receipt = current.loc[current.origin.eq("C05A_reference_receipt")]
        original = pd.read_csv(self.workspace / "Results/Tables/Limited_Data_Evaluation/learning_curves.csv").rename(columns={"model": "method"})
        keys = ["budget", "draw", "method"]
        metrics = ["n_scored", "mae_pp", "rmse_pp", "bias_pp", "interval_n", "coverage", "width_pp"]
        pd.testing.assert_frame_equal(receipt.sort_values(keys).set_index(keys)[metrics],
                                      original.sort_values(keys).set_index(keys)[metrics])

    def test_plots_are_generated(self):
        replay = os.environ.get("C05E_RESULTS")
        figures = Path(replay) if replay else self.workspace / "Results/Figures/Knowledge_Reuse"
        for name in ("thermal_transfer.png", "nonlinear_comparison.png"):
            self.assertEqual((figures / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
