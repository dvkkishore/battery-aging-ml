# Limited data, measurement robustness and shadow decisions — results

Reference-only Linear Regression was the strongest of the three limited-data comparators on KIT. Persistence had the lowest MAE on the small, warm-condition Klick chamber cohort. KIT measurement tests prioritized repeatable reference capacity and indicated weak incremental value from the processed exposure summaries in this setup. Shadow clearance was possible under some illustrative thresholds, with wide conditional risk bounds.

## A · Spend on fitting and calibration

Each result averages eight nested development draws. Each draw uses the same 225 observed assessment outcomes across all arms and budgets. Values are retention percentage points. Parentheses give the 10th–90th percentiles across draws.

| Total development specimens | Fit / calibration | Persistence MAE | Reference LR MAE | Augmented GP MAE |
|---:|---:|---:|---:|---:|
| 12 | 8 / 4 | 5.631 | 3.944 (2.524–6.028) | 5.789 (5.056–6.485) |
| 20 | 13 / 7 | 5.631 | 3.120 (2.340–4.167) | 4.342 (4.057–4.559) |
| 30 | 20 / 10 | 5.631 | 2.592 (2.416–2.812) | 3.757 (3.224–4.173) |
| 40 | 27 / 13 | 5.631 | 2.493 (2.353–2.758) | 3.238 (2.962–3.467) |
| 50 | 34 / 16 | 5.631 | 2.383 (2.291–2.495) | 2.914 (2.744–3.077) |

At 12 and 20 the calibrated intervals are unbounded under the declared allocations. GP-native coverage was 86.4% and 90.7%, respectively. For reference LR at 30, 40 and 50, coverage was 90.0%, 92.1% and 94.4%, with mean widths of 24.29, 27.32 and 28.45 pp. At 50 the calibrated GP covered 93.3% with 28.85 pp mean width. These are marginal cell observations across the held conditions. Increasing the calibration count can change the order statistic and widen the band. At 50, reference LR RMSE was 4.705 pp and mean signed error was −0.155 pp. The 12-cell LR range includes draws that performed worse than persistence.

[Learning curves](<../../../Results/Figures/Limited_Data_Evaluation/learning_curves.png>) · [Per-draw scores](<../../../Results/Tables/Limited_Data_Evaluation/learning_curves.csv>) · [Fold metrics](<../../../Results/Tables/Limited_Data_Evaluation/learning_fold_metrics.csv>) · [Matched specimen roles](<../../../Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv>)

## B · Sodium-ion protocol-specific evidence

| Klick protocol | Archive / at origin / scored | Persistence MAE (pp) | Reference LR MAE (pp) | Nominal-condition GP MAE (pp) |
|---|---:|---:|---:|---:|
| Dedicated chamber cycling | 48 / 24 / 23 | **0.508** | 0.569 | 0.804 |
| Embedded RT cycling | 19 / 16 / 16 | 2.208 | — | — |
| Dedicated calendar | 12 / 12 / 12 | 0.369 | — | — |

The chamber comparison covers eight matched condition groups at 25 and 40 °C. All 24 cells at −10 and 50 °C lacked an eligible origin. Eleven of the 20 paper-documented chamber CID cells lacked an origin. Nine had both qualifying visits, with event time relative to the forecast unverified. The one origin-eligible chamber cell without a comparable outcome had no paper-documented CID. RT outcome horizons spanned about 20.8–39.0 days and chamber horizons 19.9–40.0 days despite a nominal 30-day forecast. Calendar used a longer, protocol-aligned interval.

Chamber equal-condition MAE was 0.510 pp for persistence, 0.577 for LR and 0.837 for GP. GP native coverage was 21/23 (91.3%) with 2.92 pp mean width. A separate condition-level calibration pool was infeasible. RT and calendar are persistence-only descriptive checks with distinct operating and reference protocols. The positive KIT gains over persistence did not reproduce on the screened chamber cohort. Hours since issue, treatment histories, missingness and outcome dispersion differ across benchmarks, so absolute errors cannot be interpreted as a chemistry ranking.

[Klick cohort and missing outcomes](<../../../Results/Tables/External_Validation/Sodium_Ion_Forecasting/sodium_ion_eligibility.csv>) · [Protocol metrics](<../../../Results/Tables/External_Validation/Sodium_Ion_Forecasting/sodium_ion_protocol_metrics.csv>) · [Holdout manifest](<../../../Results/Tables/External_Validation/Sodium_Ion_Forecasting/sodium_ion_split_manifest.csv>) · [Klick paper and CID table](https://publications.rwth-aachen.de/record/1000274/files/1000274.pdf)

## C · Recorded measurements and perturbations

The progressively expanded GP inputs gave MAEs of 2.344 pp (latest retention), 2.111 (all reference features), 1.905 (references and assigned conditions), 1.905 (adding throughput) and 2.126 (also adding temperature summary). From the full model, removing the reference group raised MAE to 2.767 and removing assigned conditions raised it to 2.213. Removing throughput gave 2.123 and removing the temperature summary gave 1.905. The processed temperature feature may still be important for rig control and comparability. These are predictive ablations of one summary construction at frozen kernel settings.

| Isolated effect | 0.50 pp criterion, augmented GP | Interpretation |
|---|---|---|
| Independent input capacity noise | 0.05% SD passed, 0.10% failed | Change in fixed forecast, clean label |
| Coherent origin reading bias | 0.10% passed, 0.25% failed | Absolute signed shift examined in both directions |
| Input capacity drift | 0.50% per 28 days passed, 1.00% failed | Drift evaluated over the observed baseline-to-origin time |
| Capacity rounding | 5 mAh full step passed, 10 mAh failed | Digits in the processed Ah feature, distinct from ADC resolution |
| Temperature bias | 0.25 °C passed, 0.50 °C failed | Bias of the processed operating temperature summary |
| Independent reference-label noise | 0.10% SD passed, 0.25% failed | Shift of observed target, fixed forecast |
| Follow-up reference bias | 0.50% passed, 1.00% failed | Target shift with fixed baseline and forecast |

The reference-only LR had the same tested pass/fail transitions for input capacity noise, isolated origin bias, drift and rounding at 0.50 pp. Optional loss of temperature and throughput moved individual GP predictions even where mean MAE improved. Randomly masking 25% of optional inputs produced a worst-draw 90th percentile forecast shift of 0.581 pp. Masking 25% of required issue references left about 77% prediction availability. Whole-optional loss moved the worst-draw 90th percentile by 2.170 pp, with observed MAE lower on this particular dataset. These results separate prediction stability from average held-out error.

A shared gain cancels from the label ratio to numerical precision. The same shared gain can still affect prediction through baseline Ah as an input. Passing the 0.50 pp screen concerns specified one-factor summaries, with unverified combined and installed-rig uncertainty. The tighter 0.25 pp screen leaves several effects below their first tested positive magnitude. Both absolute error tolerances are illustrative.

[Feature groups](<../../../Results/Figures/Measurement_Robustness/measurement_groups.png>) · [Sensitivity plots](<../../../Results/Figures/Measurement_Robustness/measurement_sensitivity.png>) · [Input effects](<../../../Results/Tables/Measurement_Robustness/inputs_sensitivity.csv>) · [Label effects](<../../../Results/Tables/Measurement_Robustness/labels_sensitivity.csv>) · [Tolerance grid](<../../../Results/Tables/Measurement_Robustness/illustrative_tolerances.csv>)

## D · Shadow rules

Selected rows below use zero guard and treat unknown outcomes among proposed clearances as adverse. All 228 cutoff-eligible cells are counted. The upper bounds are conditional on a shadow clearance, at the specimen or condition level respectively. Conditioning on a selected group is distinct from risk across the entire eligible cohort.

| Threshold | Policy | Clearances | Abstain | False clearances | Cell / condition upper 95% bound | Nominal exposure-days proxy |
|---:|---|---:|---:|---:|---|---:|
| 85% | Persistence point | 225 | 0 | 34 | 19.6% / 24.6% | 4,725 |
| 85% | Reference LR bound | 24 | 195 | 0 | 11.7% / 28.3% | 504 |
| 85% | Augmented GP bound | 92 | 119 | 0 | 3.2% / 8.7% | 1,932 |
| 90% | Persistence point | 216 | 0 | 43 | 24.9% / 30.3% | 4,536 |
| 90% | Augmented GP bound | 16 | 181 | 0 | 17.1% / 39.3% | 336 |
| 95% | Persistence point | 186 | 0 | 103 | 61.5% / 70.7% | 3,906 |
| 95% | Augmented GP bound | 0 | 185 | 0 | undefined | 0 |

Physical continuation and the calibrated persistence bound produced no shadow clearances. At 85%, the augmented GP rule cleared 92 cells across 33 conditions. Zero observed false clearances translate to a 3.9% upper bound on the chance that an eligible condition has any false clearance and 8.7% conditional on a condition with at least one clearance, under the binomial assumptions. At 90%, a 0.50 pp guard reduced the augmented GP rule to 12 clearances across four conditions and about 250 measured elapsed cell-days of potential exposure, with a 52.7% conditional condition upper bound. Fewer actions reduce evidence even as the rule becomes more conservative.

At 85%, all three missing outcomes were among the persistence point clearances, producing a range of 31–34 false clearances under the two missing-outcome assumptions. No rule was chosen for deployment. All thresholds and guards were evaluated on the same retrospective campaign. There was no actual cancellation and the trained models would have required later labels from the same historical campaign.

The risk plot omits points with zero clearances because their conditional rate is undefined. Physical continuation is the zero-exposure counterfactual throughout. As a validation-budget illustration, even zero false events require at least 59 independent clearance units to put a one-sided 95% upper bound below 5%. The target risk and treatment unit would have to be specified for a real deployment.

[Risk–savings plot](<../../../Results/Figures/Test_Shortening/risk_savings.png>) · [All threshold and guard scenarios](<../../../Results/Tables/Test_Shortening/risk_savings.csv>) · [Cell actions and missingness](<../../../Results/Tables/Test_Shortening/shadow_actions.csv>) · [Locked forecasts](<../../../Results/Tables/Test_Shortening/heldout_forecasts.csv>)
