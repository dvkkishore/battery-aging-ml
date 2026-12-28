import unittest
import os
from pathlib import Path

import numpy as np
import pandas as pd

from Implementation.Campaign_Feasibility.budget import F3,F4,FORECAST,ROOT


class C07(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=Path(os.environ.get("CAMPAIGN_RESULTS", ROOT.parents[1] / "Results/Tables/Campaign_Feasibility"))

    def test_exact_costs_and_specimen_roles(self):
        ledgers=(
            ("forecast_slots",["dataset","replay","budget","clock","report_delay_days"]),
            ("f3_slots",["replay","budget","report_delay_days","scenario","policy"]),
            ("f4_slots",["replay","budget","scenario","policy"]),
        )
        for name,keys in ledgers:
            data=pd.read_csv(self.out/f"{name}.csv")
            for fields,frame in data.groupby(keys):
                cap=fields[keys.index("budget")]
                self.assertEqual(len(frame),cap)
                physical=frame.loc[frame.physical_specimen_slot]
                self.assertTrue(physical.specimen.is_unique)
                self.assertTrue(set(frame.loc[~frame.physical_specimen_slot,"specimen"]).issubset(physical.specimen))
                if name=="forecast_slots":
                    f,c,a,r,m=FORECAST[cap]
                    expected={"fit":f,"calibration":c,"assessment":a,"replication":r,"repeated_reference":m}
                elif name=="f3_slots":
                    f,c,a,m=F3[cap]
                    expected={"fit":f-2,"fit_replication":2,"calibration":c,"assessment":a,"repeated_reference":m}
                else:
                    d,f,r,a,m=F4[cap]
                    expected={"pilot":f,"assessment":a,"repeat":r,"repeated_reference":m}
                    if d:
                        expected["donor"]=d
                self.assertEqual(frame.role.value_counts().to_dict(),expected)

    def test_forecast_decisions_use_mature_disjoint_labels(self):
        costs=pd.read_csv(self.out/"forecast_slots.csv")
        decisions=pd.read_csv(self.out/"forecast_decisions.csv").fillna("")
        keys=["dataset","replay","budget","clock","report_delay_days"]
        indexed={key:frame for key,frame in costs.groupby(keys)}
        for row in decisions.itertuples():
            groups=indexed[tuple(getattr(row,k) for k in keys)]
            for role,n,members in (("fit",row.fit_released,row.fit_ids),
                                   ("calibration",row.cal_released,row.calibration_ids)):
                expected=set(groups.loc[groups.role.eq(role)&groups.release_day.le(row.freeze_day),"specimen"])
                given=set(members.split(",")) if members else set()
                self.assertEqual(len(given),n)
                self.assertEqual(given,expected)
        history=decisions.loc[decisions.clock.eq("recorded_kit")]
        self.assertTrue(history.fit_released.eq(0).all())
        self.assertTrue(history.cal_released.eq(0).all())

    def test_selection_reuses_inner_proper_fit_cost_only(self):
        sel=pd.read_csv(self.out/"forecast_selection.csv")
        dims=["dataset","replay","budget","clock","report_delay_days","wave"]
        winners=sel.loc[sel.selected].set_index(dims).inner_macro_mae_pp.sort_index()
        minimum=sel.groupby(dims).inner_macro_mae_pp.min().sort_index()
        pd.testing.assert_series_equal(winners,minimum)
        p=pd.read_csv(self.out/"forecast_predictions.csv.gz")
        match=dims+["scenario","specimen"]
        self.assertTrue(p.groupby(match).method.nunique().eq(5).all())
        self.assertGreater(p.actual_pp.isna().sum(),0)

    def test_condition_selection_keeps_reserve_and_warmup_fixed(self):
        f=pd.read_csv(self.out/"f3_slots.csv")
        grouped=["budget","replay","report_delay_days","scenario"]
        for _,frame in f.groupby(grouped):
            signatures=[]
            for _,g in frame.groupby("policy"):
                reserved=set(g.loc[g.role.isin(["calibration","assessment"]),"condition"])
                fit=set(g.loc[g.role.isin(["fit","fit_replication"]),"condition"])
                self.assertFalse(reserved&fit)
                signatures.append(tuple(sorted(g.loc[g.role.isin(["calibration","assessment"])
                                                    | (g.start_day.eq(0)&g.role.isin(["fit","fit_replication"])),
                                                    "specimen"])))
            self.assertTrue(all(v==signatures[0] for v in signatures))
        scores=pd.read_csv(self.out/"f3_budget_results.csv")
        self.assertTrue(scores.released_fit.le(scores.committed_fit).all())
        self.assertTrue(scores.loc[scores.budget.lt(50),"finite"].eq(False).all())
        self.assertTrue(scores.loc[scores.slots_at_3pp.notna(),"slots_unspent_at_3pp"].ge(0).all())

    def test_allocation_prior_matures_and_falls_back(self):
        data=pd.read_csv(self.out/"f4_slots.csv")
        keys=["budget","replay","scenario","policy"]
        for _,g in data.groupby(keys):
            d=g.loc[g.role.eq("donor")]
            if not d.empty:
                self.assertLessEqual(d.release_day.max(),g.loc[g.role.eq("pilot"),"start_day"].min()+1e-10)
                self.assertFalse(set(d.condition)&set(g.loc[g.role.isin(["pilot","repeat","assessment"]),"condition"]))
        self.assertTrue(data.loc[data.budget.eq(30),"policy"].eq("balanced").all())
        q=data.loc[data.policy.eq("shrunk_variance")&~data.prior_ready,
                   "actual_policy"].dropna()
        self.assertGreater(len(q),0)
        self.assertTrue(q.eq("balanced").all())

    def test_no_clearance_on_unbounded_intervals(self):
        p=pd.read_csv(self.out/"forecast_predictions.csv.gz")
        self.assertTrue(np.isinf(p.loc[p.calibration_groups.lt(9)&p.prediction_pp.notna(),"low_pp"]).all())
        risk=pd.read_csv(self.out/"forecast_shadow.csv.gz")
        physical=risk.loc[risk.rule.eq("physical")]
        self.assertTrue(physical.clear_n.eq(0).all())
        self.assertTrue(physical.nominal_clock_units_per_test.eq(0).all())
        early=risk.loc[risk.rule.eq("bound")&risk.clock.eq("recorded_kit")]
        self.assertTrue(early.clear_n.eq(0).all())
        self.assertTrue(early.abstention.eq(1).all())


if __name__=="__main__":
    unittest.main()
