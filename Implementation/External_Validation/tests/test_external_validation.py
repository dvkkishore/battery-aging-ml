import hashlib
import os
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from Implementation.External_Validation.experiment import ALLOCATIONS, A, CONFIG, bounds, select
from Implementation.External_Validation.evaluate import shadow
from Data.Preprocessing.prepare_external import ROOT, Y


class C06C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(os.environ.get("EXTERNAL_RESULTS", ROOT / "Results/Tables/External_Validation"))
        cls.prepared = Path(os.environ.get("EXTERNAL_PREPARED", ROOT / "Data/Preprocessing/External_Validation"))
        cls.rows = pd.read_csv(cls.prepared/"external_eligibility.csv")
        cls.splits = pd.read_csv(cls.out/"split_manifest.csv")
        cls.cases = pd.read_csv(cls.out/"predictions.csv.gz")
        cls.support = pd.read_csv(cls.out/"budget_support.csv")

    def test_receipts_and_native_counts(self):
        receipt = json.loads((self.prepared/"source_receipts.json").read_text(encoding="utf-8"))
        for name, count, ceiling in (("stroebl",1328457436,1500000000),("isu",47949205,48000000),
                                     ("bahrke",812452529,2000000000)):
            measured = sum(entry["size"] for entry in receipt[name]["files"])
            self.assertEqual(measured,count)
            self.assertLessEqual(measured,ceiling)
        path = ROOT/"Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), receipt["kit_eligibility_sha256"])
        self.assertEqual(self.rows.groupby("dataset")[Y].count().to_dict(),
                         {"bahrke_calendar":23,"isu_short":179,"isu_weekly":71,
                          "stroebl_calendar":53,"stroebl_cycle":0})
        self.assertFalse(self.rows.duplicated(["dataset","specimen"]).any())

    def test_all_roles_independent_and_caps_matched(self):
        keys = ["dataset","regime","fold","draw","cap"]
        for context,g in self.splits.groupby(keys):
            self.assertFalse(g.specimen.duplicated().any(),context)
            fit,cal = ALLOCATIONS[context[-1]]
            self.assertEqual(g.role.eq("fit").sum(),fit,context)
            self.assertEqual(g.role.eq("calibration").sum(),cal,context)
            self.assertGreater(g.role.eq("assessment").sum(),0,context)
            self.assertEqual(g.loc[g.role.eq("calibration"),"condition"].nunique(),cal)
            if context[1]=="condition":
                self.assertEqual(g.groupby("condition").role.nunique().max(),1,context)
        bahrke = self.support.loc[self.support.dataset.eq("bahrke_calendar")&self.support.regime.eq("condition")]
        self.assertTrue((~bahrke.supported).all())

    def test_kit_matches_previous_manifest(self):
        old = pd.read_csv(ROOT/"Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv").rename(columns={"budget":"cap"})
        old = old.loc[old.draw.lt(4),["fold","draw","cap","role","specimen","condition"]]
        current = self.splits.loc[self.splits.dataset.eq("kit")&self.splits.regime.eq("condition"),old.columns]
        pd.testing.assert_frame_equal(old.sort_values(list(old.columns)).reset_index(drop=True),
                                      current.sort_values(list(old.columns)).reset_index(drop=True))

    def test_native_reference_and_input_lineage(self):
        used = self.rows.loc[self.rows[Y].notna()]
        self.assertTrue(used.origin_member.ne(used.baseline_member).all())
        self.assertTrue(used.origin_member.ne(used.followup_member).all())
        for dataset,limits in (("isu_short",(3.8,5.2)),("isu_weekly",(5,10)),
                               ("stroebl_calendar",(20,65)),("bahrke_calendar",(35,95))):
            rows = used.loc[used.dataset.eq(dataset)]
            self.assertTrue(rows.followup_days.between(*limits).all())
        ba = pd.read_csv(self.prepared/"bahrke_references.csv")
        parsed = ba.loc[ba.capacity_ah.notna()]
        self.assertTrue(parsed.paired_cycles.eq(2).all())
        self.assertLess((parsed.capacity_ah-parsed.capacity_integrated_ah).abs().max(),.002)

    def test_selection_reproduced_with_proper_fit_only(self):
        a = self.splits.loc[self.splits.dataset.eq("isu_short")&self.splits.regime.eq("condition")
                            &self.splits.fold.eq(0)&self.splits.draw.eq(0)&self.splits.cap.eq(12)]
        table = self.rows.set_index("specimen")
        fit = table.loc[a.loc[a.role.eq("fit"),"specimen"]]
        selected, losses = select("isu_short",fit)
        self.assertEqual(set(losses),set(CONFIG))
        chosen = pd.read_csv(self.out/"selection.csv")
        mask = chosen.dataset.eq("isu_short")&chosen.regime.eq("condition")&chosen.fold.eq(0)&chosen.draw.eq(0)&chosen.cap.eq(12)
        self.assertEqual(selected,chosen.loc[mask & chosen.selected,"candidate"].item())

    def test_matched_forecasts_and_no_unsafe_clearance(self):
        keys = ["dataset","regime","fold","draw","cap","scenario"]
        clean = self.cases.loc[self.cases.scenario.eq("clean") & self.cases.method.isin([f"A_{k}" for k in A])]
        self.assertTrue(clean.groupby(keys+["specimen"]).method.nunique().eq(len(A)).all())
        self.assertTrue(np.isinf(clean.loc[clean.calibration_groups.lt(9),"low_pp"]).all())
        removed = self.cases.loc[self.cases.scenario.eq("issue_loss_25pct")&self.cases.prediction_pp.isna()]
        self.assertGreater(len(removed),0)
        self.assertEqual(shadow(removed,"bound",85,0)["clear_n"],0)
        self.assertEqual(shadow(removed,"bound",85,0)["abstention"],1)
        small = clean.loc[clean.cap.eq(12)]
        self.assertEqual(shadow(small,"bound",85,0)["clear_n"],0)
        indexed = small.drop_duplicates("condition").iloc[:8].copy()
        indexed[Y] = indexed.actual_pp
        self.assertTrue(np.isinf(bounds(indexed,indexed.prediction_pp)[0]))

    def test_f3_identical_reserves_f4_independent_cells(self):
        designs = pd.read_csv(self.out/"design_support.csv")
        self.assertTrue(designs.f3.any())
        decisions = pd.read_csv(self.out/"f3_manifest.csv")
        for _,frame in decisions.groupby(["dataset","replay"]):
            signatures = [sorted(part.loc[part.role.ne("acquired"),"specimens"]) for _,part in frame.groupby("policy")]
            self.assertTrue(all(signature==signatures[0] for signature in signatures))
            for _,part in frame.groupby("policy"):
                self.assertTrue(part.condition.is_unique)
        if designs.f4.any():
            alloc = pd.read_csv(self.out/"f4_manifest.csv")
            for row in alloc.itertuples():
                learned = set((row.low_fit+","+row.high_fit).split(","))
                self.assertEqual(len(learned),row.budget)
                self.assertFalse({row.low_assessment,row.high_assessment}&learned)


if __name__ == "__main__":
    unittest.main()
