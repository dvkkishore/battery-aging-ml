# Joint forecasting, measurement and shadow shortening — results

Reference-only Linear Regression had the lowest mean MAE at every original KIT budget on recorded inputs. More development specimens improved point forecasts, but did not guarantee tighter bands or more proposed shortening. The simulated loss of required references made the difference between forecast accuracy and actionable coverage especially large at cap 30.

All rows below average the eight original development draws unless explicitly stated. Each draw uses 228 held issue-eligible cells in 76 conditions, with 225 measured outcomes. The three unknown outcomes stay in all decision denominators. [Clean forecasts](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/clean_forecasts.csv.gz>) · [Clean replay reconciliation](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/reconciliation.json>)

## Development budget and calibration

| Development cap | Fit / calibration | Persistence MAE | Reference LR MAE | Augmented GP MAE | Clean finite folds across draws | Finite folds with outage | Issue cases with finite bands under outage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 8 / 4 | 5.631 | 3.944 | 5.789 | 0 / 40 | 0 / 40 | 0.0% |
| 20 | 13 / 7 | 5.631 | 3.120 | 4.342 | 0 / 40 | 0 / 40 | 0.0% |
| 30 | 20 / 10 | 5.631 | 2.592 | 3.757 | 40 / 40 | 5 / 40 | 9.6% |
| 40 | 27 / 13 | 5.631 | 2.493 | 3.238 | 40 / 40 | 27 / 40 | 51.4% |
| 50 | 34 / 16 | 5.631 | 2.383 | 2.914 | 40 / 40 | 38 / 40 | 71.7% |

MAE uses percentage points of reference capacity retention (pp). Outage rows use the same point forecasts as assessment-only outage, with degraded calibration inputs and no replacement of missing calibration cells. The mean number of usable calibration groups was 7.08, 9.38 and 11.50 at caps 30, 40 and 50. At cap 30 the range was 4–10, even though ten were budgeted. The finite-band percentages include all issue cases, including missing issue references and unbounded folds. [By-fold calibration](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/fold_calibration.csv>) · [Per-draw forecast metrics](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/forecast_metrics.csv>)

Clean reference LR mean width increased from 24.29 pp at cap 30 to 28.45 pp at 50 as empirical coverage rose from 90.0% to 94.4%. Clean augmented GP width increased from 27.03 to 28.85 pp with coverage rising from 90.1% to 93.3%. The rank rule uses the largest residual at each of the 10-, 13- and 16-condition calibration allocations. The realized maximum can rise as more conditions contribute residuals, while refitting also changes their magnitudes. Under the matched outage, cap-30 finite bands covered 94.1% for LR and 91.9% for GP where both a band and measured label remained, but only 9.6% of all issue cases had a finite band. At cap 50, coverage on the finite subset was 92.1% and 90.9%, with widths of 24.51 and 26.81 pp. Widths across scenarios describe different available calibration and assessment subsets.

![Development budget, measurement stress and finite-band availability](<../../../Results/Figures/Test_Shortening/Joint_Forecasting_and_Shortening/learning_measurement_calibration.png>)

## Measurement quality and input availability

| Cap 50 scenario | Forecasts available | Persistence MAE | Reference LR MAE | Augmented GP MAE | LR / GP mean 90th-percentile forecast shift |
|---|---:|---:|---:|---:|---:|
| Recorded measurements | 100.0% | 5.631 | 2.383 | 2.914 | 0 / 0 pp |
| Capacity stack | 100.0% | 5.641 | 2.800 | 3.476 | 1.90 / 2.14 pp |
| Instrument stack | 100.0% | 5.641 | 2.800 | 3.506 | 1.90 / 2.60 pp |
| Issue outage | 75.2% | 5.568 | 2.767 | 3.446 | 1.87 / 2.59 pp |

The outage MAEs use only available forecasts and observed outcomes. On that same subset LR and GP would have scored 2.345 and 2.866 pp on recorded measurements. An apparent improvement after dropping cases does not establish improved reliability. At cap 12 the capacity stack's mean within-draw 90th-percentile shift was 5.14 pp for LR, versus 1.90 pp at 50. Its cap-12 average MAE rose from 3.944 to 4.101 pp. Average error alone hides this instability.

The cap-50 illustrative 0.50 pp shift criterion was exceeded by reference LR at the smallest independent-capacity-noise level tested (0.05% SD). It passed 0.10% isolated origin bias but failed 0.25%, and passed one-hour timestamp rounding but failed six-hour rounding. For full GP, 0.05% independent capacity noise and 5 mAh rounding passed, while 0.10% and 10 mAh failed. The first tested 0.25 °C thermal bias and one-hour timestamp rounding already failed for full GP at this cap. These are isolated replay transitions and depend on the fit, summary definition and installed measurement context. [Tolerance screen](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/measurement_tolerance_screen.csv>) · [Scenario definitions](<Protocol.md>)

Among the nine GP ablations at cap 50, the latest-reference arm reached 2.587 pp on recorded data and 2.873 pp under matched outage. Reference plus nominal conditions reached 2.612 and 3.174 pp. The full model reached 2.914 and 3.446 pp. Removing the thermal summary gave 2.629 and 3.232 pp. At threshold 90% and zero guard under matched outage, the latest-reference GP proposed 19.38 clearances per draw versus 8.00 with full GP, with no observed or unknown adverse clearances in those two replay slices. The latest-reference arm's mean conditional condition upper risk bound was still 25.8% in the six active draws. This uses the same fixed GPR settings, required issue gate and independent-role calibration. [Forecast and calibration metrics](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/forecast_metrics.csv>) · [Decision metrics](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/risk_savings.csv.gz>)

Perturbing only the label can change the apparent policy outcome even when actions are sealed. The 95% persistence-point comparator made 186 proposals and had 103 adverse observed outcomes. A ±1% bias applied only to the follow-up reading shifted the 90th percentile of labels by 0.986 pp and changed this count to 76 or 128 among the same 186 proposals. This is classification sensitivity to the reference measurement. [Reference-label replay](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/reference_labels.csv>)

![Origin-bias sensitivity and coverage](<../../../Results/Figures/Test_Shortening/Joint_Forecasting_and_Shortening/measurement_sensitivity.png>)

## Shadow shortening and risk

Selected rows use the 90% threshold and zero guard for split-bound policies. The false count treats unknown outcomes among proposed clearances as adverse. Nominal exposure-days are per 228-cell assessment draw. Conditional condition bounds are means over active draws only, with the number of such draws shown. They use the shadow-shortening evaluation one-sided exact binomial calculation under an independence assumption and are neither pooled estimates nor evidence of deployment safety.

| Cap | Measurement / calibration | Policy | Proposed | Abstain | Adverse / unknown proposed | Nominal exposure-days | Active draws / mean conditional upper bound |
|---:|---|---|---:|---:|---:|---:|---:|
| 30 | Recorded | Reference LR bound | 41.50 | 158.63 | 0.125 | 871.50 | 8/8 · 21.9% |
| 30 | Recorded | Augmented GP bound | 12.00 | 200.00 | 0 | 252.00 | 8/8 · 65.1% |
| 30 | Matched outage | Reference LR bound | 0.75 | 225.75 | 0 | 15.75 | 2/8 · 79.1% |
| 30 | Matched outage | Augmented GP bound | 0.63 | 226.75 | 0 | 13.13 | 2/8 · 79.1% |
| 40 | Matched outage | Reference LR bound | 16.75 | 199.63 | 0 | 351.75 | 7/8 · 30.4% |
| 50 | Recorded | Reference LR bound | 23.75 | 181.50 | 0 | 498.75 | 6/8 · 24.0% |
| 50 | Recorded | Augmented GP bound | 14.13 | 199.75 | 0 | 296.63 | 6/8 · 38.0% |
| 50 | Matched outage | Reference LR bound | 23.88 | 185.75 | 0 | 501.38 | 6/8 · 20.4% |
| 50 | Matched outage | Augmented GP bound | 8.00 | 205.75 | 0 | 168.00 | 6/8 · 52.6% |
| 50 | Recorded | Persistence point comparator | 216 | 0 | 43 | 4,536 | 8/8 · 30.3% |
| All | Any | Physical continuation | 0 | 0 | 0 | 0 | 0/8 · undefined |

Fractional case counts are means over draws. For example, 0.125 at cap 30 corresponds to one false LR clearance in one draw at 90%. The 0.5 pp guard removed that one observed false clearance while reducing mean LR proposals from 41.50 to 37.25. At cap 50, the same guard reduced clean GP proposals from 14.13 to 11.13 and increased the active-draw mean upper condition bound from 38.0% to 46.8%, with zero observed or unknown adverse proposals in both slices. Fewer proposals can leave less evidence about conditional risk even as the rule becomes more conservative.

The persistence point comparator's 90% bracket is 42–43 adverse proposals out of 216 (19.4%–19.9%). At cap 50, LR had almost the same mean proposal count under recorded measurements and matched outage. That similarity can coexist with different proposed cases, a fall in finite-band availability from 100% to 71.7%, and narrower bands on the subsets that retained calibration support.

shadow-shortening evaluation's calibrated persistence policy used its original early forecasting benchmark development/calibration splits. With the new limited-data evaluation residual samples at cap 30, calibrated persistence proposed 24.63 cases on average at the 90% threshold, with up to nine adverse-or-unknown in a draw. Reusing the same decision rule with different calibration samples can change its behavior. The risk CSV gives per-draw false-clearance counts and both missing-outcome brackets. [All threshold and guard results](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/risk_savings.csv.gz>) · [Example cell actions](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/example_actions.csv>)

The risk plot shows all four thresholds at cap 50 with guard points along each curve. It uses mean exposure-days over all draws and mean conditional upper bounds over the draws with at least one proposal. A missing curve means no finite conditional result for that method and slice. Both axes describe the historical replay.

![Risk and nominal exposure under the existing threshold and guard grid](<../../../Results/Figures/Test_Shortening/Joint_Forecasting_and_Shortening/risk_savings.png>)
