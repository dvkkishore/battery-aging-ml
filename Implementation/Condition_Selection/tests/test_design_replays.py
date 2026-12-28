"""Verify isolation, maturity, common budgets and metric identities on real KIT/Klick data."""

import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Implementation.Condition_Selection.condition_design import FOLDS, INITIAL_RUNS, MAX_RUNS, PLANNED_DAYS, REPETITIONS
from Implementation.Specimen_Allocation.allocation import MIN_DONORS


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay = os.environ.get("BRANCH2_RESULTS")
        tables = ROOT.parents[1] / "Results/Tables"
        selection = Path(replay) if replay else tables / "Condition_Selection"
        allocation = Path(replay) if replay else tables / "Specimen_Allocation"
        paths = {p for directory in (selection, allocation) for p in directory.glob("*.csv")}
        cls.t = {p.stem: pd.read_csv(p) for p in sorted(paths)}
        figures = ROOT.parents[1] / "Results/Figures"
        cls.result_selection = Path(replay) if replay else figures / "Condition_Selection"
        cls.result_allocation = Path(replay) if replay else figures / "Specimen_Allocation"

    def test_pools_and_missing_outcomes(self):
        kit = self.t["kit_pool"]
        self.assertEqual(len(kit), 144)
        self.assertEqual(kit.comparable.sum(), 141)
        self.assertEqual(kit.complete_triplicate.sum(), 138)
        self.assertEqual(set(kit.loc[~kit.complete_triplicate, "condition"]), {"P024", "P044"})
        klick = self.t["klick_pool_counts"]
        calendar = klick[klick["mode"].eq("calendar")]
        self.assertEqual(sorted(calendar.comparable), [3, 3, 3, 3])
        self.assertEqual(calendar.schedule.nunique(), 2)

    def test_f3_identical_reserves_anchors_and_cost(self):
        actions = self.t["f3_allocation_manifest"]
        pools = self.t["f3_pool_manifest"]
        predictions = self.t["f3_predictions"]
        self.assertEqual(actions.groupby(["replay", "holdout_fold"]).ngroups, REPETITIONS * FOLDS)
        for key, group in pools.groupby(["replay", "holdout_fold"]):
            assigned = actions[(actions.replay == key[0]) & (actions.holdout_fold == key[1])]
            held = group.loc[group.pool_role.eq("reserved")]
            self.assertTrue(set(assigned.condition).isdisjoint(held.condition))
            self.assertEqual(group.condition.nunique(), 46)
            self.assertTrue(group.groupby("condition").pool_role.nunique().eq(1).all())
            expected = set(group.loc[group.initial_run, "specimen"])
            order = group.set_index("specimen").specimen_draw_order
            for (_, _), arm in assigned.groupby(["report_delay_days", "policy"]):
                self.assertEqual(set(arm.loc[arm.wave.eq(0), "specimen"]), expected)
                self.assertEqual(len(expected), INITIAL_RUNS)
                self.assertEqual(len(arm), MAX_RUNS)
                self.assertEqual(arm.condition.nunique(), MAX_RUNS - 2)
                self.assertFalse(arm.specimen.duplicated().any())
                self.assertTrue(arm.loc[arm.wave.gt(0), "specimen"].map(order).eq(0).all())
                self.assertTrue(arm.planned_channel_days.eq(PLANNED_DAYS).all())
            scored = predictions.loc[(predictions.replay == key[0]) & (predictions.holdout_fold == key[1])]
            for _, trial in scored.groupby(["policy", "report_delay_days", "committed_runs"]):
                self.assertEqual(set(trial.condition), set(held.condition))
        target = self.t["kit_pool"].groupby("condition").target_retention_pp.mean()
        np.testing.assert_allclose(predictions.reserved_mean_pp, predictions.condition.map(target))

    def test_f3_delayed_prediction_inputs_and_pending_limit(self):
        actions = self.t["f3_allocation_manifest"]
        scores = self.t["f3_scores"]
        keys = ["replay", "holdout_fold", "report_delay_days", "policy"]
        for key, group in actions.groupby(keys):
            by_wave = group.sort_values("sequence")
            for wave, batch in by_wave.groupby("wave"):
                day = batch.launch_day.iloc[0]
                older = by_wave.loc[by_wave.wave.lt(wave)]
                ready = int(older.release_day.le(day).sum())
                self.assertTrue(batch.released_before_wave.eq(ready).all())
                self.assertEqual(batch.pending_including_this_commit.iloc[-1], len(older) - ready + len(batch))
                if wave:
                    self.assertLessEqual(len(older) - ready + len(batch), 8)
                self.assertTrue(batch.release_day.gt(day).all())
        end = scores.loc[scores.snapshot.eq("completed_budget")]
        self.assertTrue(end.committed_runs.eq(end.released_runs).all())
        decision = scores.loc[scores.snapshot.eq("decision")]
        self.assertTrue(decision.pending_runs.ge(4).all())
        used = actions.merge(decision[keys + ["committed_runs", "assessment_day", "released_runs"]], on=keys)
        used = used.loc[used.sequence.le(used.committed_runs)].copy()
        used["mature"] = used.release_day.le(used.assessment_day + 1e-10)
        recomputed = used.groupby(keys + ["committed_runs"]).agg(n=("mature", "sum"), expected=("released_runs", "first"))
        self.assertTrue(recomputed.n.eq(recomputed.expected).all())

    def test_f3_information_and_scores(self):
        scores = self.t["f3_scores"]
        preds = self.t["f3_predictions"]
        entry = scores.loc[scores.snapshot.eq("completed_budget")]
        keys = ["replay", "holdout_fold", "report_delay_days", "policy", "committed_runs"]
        obs = preds.assign(ae=(preds.prediction_pp - preds.reserved_mean_pp).abs()).groupby(keys).ae.mean()
        np.testing.assert_allclose(entry.set_index(keys).mae_pp.sort_index(), obs.sort_index())
        self.assertTrue(entry.fraction_prior_variance_removed.between(0, 1).all())
        for _, group in entry.groupby(keys[:-1]):
            self.assertTrue(group.sort_values("committed_runs").fraction_prior_variance_removed.diff().dropna().ge(-1e-9).all())

    def test_f4_fixed_panel_and_historical_donors(self):
        panel = self.t["f4_kit_contrasts"]
        full = panel.loc[panel.eligible]
        self.assertEqual(len(full), 10)
        targets = set(full.low_condition) | set(full.high_condition)
        donors = self.t["f4_kit_donors"]
        self.assertTrue(targets.isdisjoint(donors.condition))
        prior = self.t["f4_kit_prior"]
        self.assertTrue(prior.n_donors.ge(MIN_DONORS).all())
        pools = self.t["f4_pool_manifest"]
        ledger = self.t["f4_allocation_manifest"]
        for replay, allocation in ledger.groupby("replay"):
            p = pools[pools.replay == replay]
            self.assertEqual(set(p.condition), targets)
            self.assertEqual(p.specimen.nunique(), 60)
            self.assertTrue(set(allocation.specimen).isdisjoint(p.loc[p.role.eq("reserve"), "specimen"]))
            pilot = set(p.loc[p.role.eq("pilot"), "specimen"])
            for policy, arm in allocation.groupby("policy"):
                self.assertEqual(set(arm.loc[arm.wave.eq(0), "specimen"]), pilot)
                self.assertEqual(len(arm), 40)
                self.assertTrue(arm.groupby("condition").size().eq(2).all())
                for wave, current in arm.groupby("wave"):
                    if wave:
                        self.assertGreaterEqual(current.start_day.min(), arm.loc[arm.wave.lt(wave), "release_day"].max())
                if policy == "shrunk_variance":
                    self.assertTrue(arm.loc[arm.role.eq("repeat"), "prior_variance_pp2"].is_monotonic_decreasing)

    def test_f4_reserved_scores_and_matched_budgets(self):
        s = self.t["f4_scores"]
        keys = ["replay", "contrast", "committed_runs"]
        self.assertTrue(s.groupby(keys).reserved_contrast_pp.nunique().eq(1).all())
        self.assertTrue(s.groupby(keys).policy.nunique().eq(2).all())
        np.testing.assert_allclose(s.error_pp, s.estimate_pp - s.reserved_contrast_pp)
        self.assertTrue(s.reserved_covered.eq(s.reserved_contrast_pp.between(s.predictive_low_pp,
                                                                          s.predictive_high_pp)).all())
        self.assertEqual(sorted(s.committed_runs.unique()), [20, 25, 30, 35, 40])
        for end in (20, 40):
            paired = s.loc[s.committed_runs.eq(end)].pivot(index=["replay", "contrast"], columns="policy",
                                                          values="estimate_pp")
            np.testing.assert_allclose(paired.balanced, paired.shrunk_variance)
        self.assertEqual(len(self.t["f4_klick_feasibility"]), 5)
        self.assertTrue((self.result_selection / "f3_resource_efficiency.png").is_file())
        self.assertTrue((self.result_allocation / "f4_resource_efficiency.png").is_file())


if __name__ == "__main__":
    unittest.main()
