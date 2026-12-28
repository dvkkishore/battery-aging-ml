import unittest
import os
from pathlib import Path

import numpy as np
import pandas as pd

from Data.Preprocessing.extract_waveforms import PRIOR, ROOT, SHAPE, receipt_path
from Implementation.Knowledge_Reuse.Advanced_Comparisons.compare import FEW_SHOT, KEY, RETAINED, paired_shapes, usable
from Implementation.Knowledge_Reuse.Advanced_Comparisons.models import prior_fade


class C06DTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=Path(os.environ.get("ADVANCED_RESULTS", ROOT / "Results/Tables/Knowledge_Reuse/Advanced_Comparisons"))
        cls.prepared=Path(os.environ.get("ADVANCED_PREPARED", ROOT / "Data/Preprocessing/Waveform_Features"))
        cls.elig=pd.read_csv(receipt_path(PRIOR, "prepared/external_eligibility.csv"))
        cls.shapes=pd.read_csv(cls.prepared/"shapes.csv")
        cls.p=pd.read_csv(cls.out/"predictions.csv.gz",low_memory=False)
        cls.splits=pd.read_csv(receipt_path(PRIOR, "results/split_manifest.csv"))

    def test_issue_only_shape_lineage(self):
        for r in self.shapes.itertuples():
            native=self.elig.loc[self.elig.dataset.eq(r.dataset)&self.elig.specimen.eq(r.specimen)].iloc[0]
            member=native[f"{r.visit}_member"]
            if r.dataset.startswith("isu"):
                self.assertEqual(r.member.rsplit("#",1)[1],"col0" if r.visit=="baseline" else "col1")
                self.assertIn(f"/{r.specimen}.csv",r.member)
            else:
                self.assertEqual(r.member,member)
                self.assertNotEqual(r.member,native.followup_member)
        shape=paired_shapes(self.shapes)
        self.assertEqual(len(usable(shape,"bahrke_calendar")),23)
        self.assertEqual(len(usable(shape,"stroebl_calendar")),53)
        cyc=pd.read_csv(self.prepared/"cycle_gate.csv")
        self.assertTrue(cyc.candidate_early_pairs.eq(100).all())
        self.assertTrue(cyc.logged_rest_blocks.eq(0).all())
        with np.load(self.prepared/"cycle_input_scout.npz") as scout:
            waves=scout["values"]
            self.assertEqual(waves.shape,(3,100,2,50,3))
            self.assertTrue(np.isfinite(waves).all())
            self.assertTrue((waves[:,:,:,0,2]==0).all())

    def test_pretraining_excludes_held_cells_and_conditions(self):
        frame=pd.read_csv(self.out/"pretraining_manifest.csv")
        keys=["dataset","regime","fold","draw","cap"]
        outer={k:g for k,g in self.splits.groupby(keys)}
        for ctx,g in frame.groupby(keys):
            roles=outer[ctx]
            held=roles.loc[roles.role.ne("fit")]
            by_method={k:v for k,v in g.groupby("method")}
            for method,batch in by_method.items():
                self.assertTrue(batch.specimen.is_unique)
                if batch.source.eq(ctx[0]).all():
                    self.assertFalse(set(batch.specimen)&set(held.specimen))
                    if ctx[1]=="condition":
                        conditions=set(self.elig.loc[self.elig.dataset.eq(ctx[0])
                            &self.elig.specimen.isin(batch.specimen),"condition"])
                        self.assertFalse(conditions&set(held.condition))
                if method=="ssl_fit_only":
                    self.assertTrue(batch.label_in_proper_fit.all())
            if "ssl_cross" in by_method:
                self.assertEqual(len(by_method["ssl_cross"]),len(by_method["ssl_local"]))
                self.assertFalse(by_method["ssl_cross"].label_in_proper_fit.any())
            if "pca_local" in by_method:
                self.assertEqual(set(by_method["pca_local"].specimen),set(by_method["ssl_local"].specimen))

    def test_true_leave_temperature_out_and_matched_budgets(self):
        m=pd.read_csv(self.out/"fewshot_manifest.csv")
        for ctx,g in m.groupby(["regime","fold","draw","cap"]):
            target=float(ctx[0].split("C")[0])
            self.assertTrue(g.specimen.is_unique)
            self.assertTrue(g.loc[g.role.ne("source"),"temperature"].eq(target).all())
            self.assertTrue(g.loc[g.role.eq("source"),"temperature"].ne(target).all())
            self.assertEqual((g.role.eq("fit").sum(),g.role.eq("calibration").sum()),FEW_SHOT[ctx[-1]])
            self.assertEqual(g.loc[g.role.eq("calibration"),"condition"].nunique(),FEW_SHOT[ctx[-1]][1])

    def test_reuses_values_and_routes_optional_loss(self):
        ref=self.p[self.p.method.isin(RETAINED.values())&self.p.scenario.eq("clean")]
        old=pd.read_csv(receipt_path(PRIOR, "results/predictions.csv.gz"),low_memory=False)
        old=old.loc[old.method.isin(RETAINED)&old.scenario.eq("clean")].copy()
        old["method"]=old.method.map(RETAINED)
        keys=[k for k in KEY if k!="panel"]+["specimen"]
        a=ref.merge(old[keys+["prediction_pp"]],on=keys,validate="one_to_one",suffixes=("","_old"))
        self.assertEqual(len(a),len(ref))
        np.testing.assert_array_equal(a.prediction_pp,a.prediction_pp_old)
        missing=self.p.loc[self.p.method.eq("ssl_local")&self.p.scenario.eq("voltage_missing_25pct")&self.p.fallback]
        controls=self.p.loc[self.p.method.eq("C06C_Ridge")]
        keys=[k for k in KEY if k!="method"]+["specimen"]
        a=missing.merge(controls[keys+["prediction_pp","low_pp","high_pp"]],on=keys,suffixes=("","_ref"),
                        validate="one_to_one")
        self.assertGreater(len(a),0)
        for key in ("prediction_pp","low_pp","high_pp"):
            np.testing.assert_array_equal(a[key],a[f"{key}_ref"])
        self.assertGreater(self.p.actual_pp.isna().sum(),0)

    def test_calibration_rank_and_calendar_at_issue(self):
        small=self.p.loc[self.p.calibration_groups.lt(9)]
        self.assertGreater(len(small),0)
        self.assertTrue(np.isinf(small.low_pp).all())
        frame=self.elig.loc[self.elig.dataset.eq("bahrke_calendar")&self.elig.origin_retention_pp.notna()].copy()
        a=prior_fade(frame,"bahrke_calendar",.5)
        frame["followup_days"]=1000.
        np.testing.assert_array_equal(a,prior_fade(frame,"bahrke_calendar",.5))
        self.assertFalse(self.p.duplicated(KEY+["specimen"]).any())


if __name__=="__main__":
    unittest.main()
