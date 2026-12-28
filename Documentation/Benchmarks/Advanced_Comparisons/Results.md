# Advanced forecasting comparisons — results

The strongest advanced-method result is **small-label use of mature same-protocol source data**. Temperature transfer helps the warmest Stroebl target when only three proper-fit labels exist. With eight proper-fit labels, target LR leads on the same target. Calendar time-law priors help on specific panels. The tested waveform SSL offers no consistent advantage over the retained reference estimators, including when its encoder is transferred across the two calendar chemistries.

## Same-protocol transfer and few-shot adaptation

Median held-specimen MAE in percentage points of baseline capacity. Caps include separate calibration. The source-only forecast consumes zero proper-fit target labels. For each row, the source was trained on the other two Stroebl temperature domains.

| Target | Cap | Target LR | Target Ridge | Target GPR | Source only | Source + intercept | Source-prior update |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 °C | 4 | 0.319 | 0.282 | 0.325 | 0.063 | 0.081 | 0.063 |
| 10 °C | 8 | 0.115 | 0.139 | 0.232 | 0.063 | 0.067 | 0.065 |
| 23 °C | 4 | 0.745 | 0.574 | 0.547 | 0.148 | 0.167 | 0.143 |
| 23 °C | 8 | 0.248 | 0.287 | 0.397 | 0.148 | 0.161 | 0.140 |
| 45 °C | 4 | 0.600 | 0.609 | 0.924 | 0.296 | 0.204 | 0.207 |
| 45 °C | 8 | 0.161 | 0.323 | 0.598 | 0.296 | 0.195 | 0.186 |
| 45 °C | 12 | 0.138 | 0.186 | 0.362 | 0.296 | 0.199 | 0.164 |

At 45 °C and total cap 4, the prior update reduces paired median MAE by **0.129 pp** versus equal-strength zero-prior Ridge. Its MAE IQR is 0.180–0.242 pp and median signed error is **+0.182 pp**, so meaningful point improvement coexists with upward bias. The source-only arm already leads at 10 °C. These differences are conditional on source settings, selection and the narrow early retention range. At 10 and 23 °C the cap-12 split cannot preserve the assessment reserve and distinct calibration groups. All evaluated caps are point-only under the 90% rank rule. Source temperatures use 32–38 mature labels and multiple conditions within one experimental campaign. The held target reserves 5–7 separate specimens, one per SOC condition. Laboratory and stage effects may be confounded with temperature. [Few-shot curve](<../../../Results/Figures/Knowledge_Reuse/Advanced_Comparisons/fewshot_temperature_transfer.png>) · [Role and support](<../../../Results/Tables/Knowledge_Reuse/Advanced_Comparisons/fewshot_manifest.csv>)

## Reconstructed waveform and physics evidence

The table gives clean, split-median MAE at selected supported caps. Specimen rows use the full locked independent validation assessment panel, including conditions absent from a given small fit. The earlier independent validation report also shows a seen-condition slice. The linear, Ridge and augmented-GP controls here reuse their earlier forecasts exactly.

| Lane and holdout | Cap | LR | Ridge | GP | Fixed pooled shape | Local masked SSL | Cross-study masked SSL | Square-root prior + Ridge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bahrke specimen | 12 | 0.597 | 0.662 | 0.917 | 0.753 | 0.735 | 0.684 | **0.531** |
| Stroebl whole condition | 12 | 0.130 | 0.185 | 0.615 | 0.315 | 0.310 | 0.299 | **0.106** |
| Stroebl specimen | 30 | 0.131 | 0.129 | 0.272 | 0.132 | 0.139 | 0.140 | 0.126 |
| ISU short protocol-ID | 30 | 0.395 | 0.430 | 1.093 | 0.475 | 0.477 | — | — |
| ISU short specimen | 50 | 0.350 | 0.361 | 0.575 | 0.424 | 0.438 | — | — |
| ISU long specimen | 50 | 0.729 | 0.729 | 0.911 | 0.816 | 0.866 | — | — |

- **Time-law controls.** Bahrke's fixed square-root continuation achieves 0.458 pp MAE vs 0.777 for linear time continuation and 0.597 for reference LR. Its median RMSE is 0.681 pp and signed error is +0.381 pp. No finite band is available. The square-root residual Ridge improves on same-feature direct Ridge by a paired 0.054 pp in Bahrke and 0.019 pp on Stroebl held conditions. On Stroebl held specimens at cap 30, the same residual intervention worsens the paired median by 0.005 pp. The signed bias and different performance across scopes argue for a native-calendar challenger, with no transfer of the fitted law implied.
- **Representation and label budget.** Short ISU specimen local SSL improves from 0.738 to 0.438 pp as development rises from 12 to 50. Its reference LR moves from 0.446 to 0.350 pp. Local SSL exceeds reference Ridge's error in the paired median for all short and long ISU panels. On Stroebl cap 30 its paired difference versus reference Ridge is −0.004 pp and its same-roster PCA and fixed-shape differences are also small. Proper-fit-only pretraining does not change the overall conclusion. Cross-study SSL versus same-count local SSL changes the paired median by **+0.027 pp in Bahrke** and **−0.000 pp in Stroebl at 30**. The Bahrke cross-study marginal median of 0.684 pp is below local SSL's 0.735 pp, illustrating why paired splits matter. These are configuration-level results for the tested linear pretext task.
- **Compute and data accounting.** Local and external encoders use at most 24 independent traces. Calendar comparisons use 11 per source at Bahrke cap 12 and 23 on Stroebl specimen holdouts. Extra local prefixes are outside calibration and assessment, and their collection is an additional resource. Reference labels are matched across arms. Median host CPU time is approximately 0.8–1.2 ms for encoder pretraining and 9–10 ms for a representation head and its scenario predictions. The raw parsing run is separate; its dominant operation is streaming accepted reference and cycling CSVs. No accelerator was required for modelling. [Timings and reconstruction diagnostics](<../../../Results/Tables/Knowledge_Reuse/Advanced_Comparisons/timings.csv>)

[Learning curves](<../../../Results/Figures/Knowledge_Reuse/Advanced_Comparisons/representation_learning.png>) · [Complete summary](<../../../Results/Tables/Knowledge_Reuse/Advanced_Comparisons/summary.csv>) · [Paired split differences](<../../../Results/Tables/Knowledge_Reuse/Advanced_Comparisons/paired_deltas.csv>)

## Uncertainty and optional sensor stress

At short-ISU cap 50 in specimen evaluation, reference Ridge covers 92.2% with median width 1.995 pp. Local SSL covers 93.3% with width 2.161 pp while giving higher MAE. Stroebl cap 30 reference Ridge has 91.7% coverage and width 0.608 pp. Its calendar prior plus Ridge has 88.9% and 0.583 pp, and local SSL 94.4% and 0.717 pp. These are retrospective case-level summaries of repeated splits. The calibration grouping and dependence still apply. The test condition distribution and measurement-error model must be validated independently.

| Specimen panel | Local SSL clean | 5 mV quantization | 5 mV drift | 25% optional-voltage outage | Quantization + signed 0.25% issue-Ah error |
|---|---:|---:|---:|---:|---:|
| Bahrke cap 12 | 0.735 | 0.755 | 0.752 | 0.681 | 0.723 |
| Stroebl cap 30 | 0.139 | 0.162 | 0.135 | 0.139 | 0.307 |
| ISU short cap 50 | 0.438 | 0.489 | 0.440 | 0.425 | 0.517 |
| ISU long cap 50 | 0.866 | 0.967 | 0.870 | 0.817 | 0.993 |

When optional traces are unavailable, the forecast falls back to the separately calibrated reference Ridge. The fallback removes less helpful waveform features in some draws, which can lower median error. In the combined Stroebl scenario, fixed clean local SSL coverage falls from **94.4% to 63.9%**, and reference-only Ridge's MAE rises from 0.129 to 0.324 pp under the same retained issue-Ah bias. The simulated sensor distortions leave observed labels unchanged and establish no sensor specification. [Measurement stress plot](<../../../Results/Figures/Knowledge_Reuse/Advanced_Comparisons/measurement_stress.png>) · [All uncertainties and missing counts](<../../../Results/Tables/Knowledge_Reuse/Advanced_Comparisons/resample_metrics.csv>)

## Rig implications

Prioritize comparable baseline and issue Ah, reference protocol/temperature, calibrated I/V/time and traceable issue-time and planned exposure clocks. These already support reference LR/Ridge, source-assisted updates when justified, and a calendar time-law challenger. Optional voltage waveforms are valuable for diagnostics and future representation studies. Their forecast value must justify capture and calibration overhead on new cohorts. Timestamp and store physical specimen and equipment lineage in both labeled and unlabeled records. Explicitly record measured post-charge rest and cycle phase boundaries if a future checkpoint pilot needs them. Preserve an optional-feature fallback and continue the physical test when a required issue reference or decision-grade uncertainty is unavailable. Separate the customer's scheduled tests into physical specimens, repeated measurements, shared equipment blocks, development and untouched assessment before translating any budget figure into a study plan.
