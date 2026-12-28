# Independent validation and Track A/B — results

Reference-only Linear Regression is the strongest simple comparator across these native tasks. Track B often selects a linear or shrunk-linear model and improves on the frozen augmented GP in whole-condition evaluations. It provides little repeatable improvement over predeclared LR. The limited-data Bahrke results are point forecasts for new specimens in represented conditions.

## Budget and evaluation support

| Study lane | Issued / scored | Whole-condition or protocol-ID development caps | Unseen-specimen development caps |
|---|---:|---|---|
| KIT | 228 / 225 | 12, 20, 30, 40, 50 | 12, 20, 30, 40, 50 |
| Stroebl calendar | 53 / 53 of 66 acquired | 12 | 12, 20, 30 |
| ISU short | 179 / 179 | 12, 20, 30 | 12, 20, 30, 40, 50 |
| ISU longer | 72 / 71 | 12 | 12, 20, 30, 40, 50 |
| Bahrke calendar | 23 / 23 of 24 acquired | None at requested caps | 12; one of 16 splits could not support Track B inner grouping |

Budgets count proper-fit plus calibration labels. Separate assessment reservations are eight Bahrke, 18 Stroebl, 18 longer-ISU, 45 short-ISU and 76 KIT cells per held-specimen panel. For example, 50 short-ISU development specimens and its fixed 45-cell panel consume 95 distinct specimens, with a median of 31 in the fit-seen assessment slice. All requested missing-cap reasons are in the [split](<../../../Results/Tables/External_Validation/split_manifest.csv>) and [budget manifests](<../../../Results/Tables/External_Validation/budget_support.csv>). Whole-condition evaluation spends one development specimen per treatment. Seen-condition curves at different caps can have different test slices because the larger fit sets represent more treatments. Their support and scores are in [per-split metrics](<../../../Results/Tables/External_Validation/fold_metrics.csv>).

## Track A/B performance

Each row gives median split-level MAE in points of baseline capacity at the largest supported budget for that study and regime. The observed performance is on the stated reference horizon. See the [complete comparison](<../../../Results/Tables/External_Validation/comparison.csv>) and [paired deltas](<../../../Results/Tables/External_Validation/paired_deltas.csv>).

| Lane and holdout | Cap | Persistence | Linear | Ridge | Augmented GP | Track B |
|---|---:|---:|---:|---:|---:|---:|
| KIT whole condition | 50 | 6.079 | 2.205 | 2.337 | 3.080 | 2.476 |
| KIT unseen specimen | 50 | 5.384 | 2.028 | 2.086 | 1.370 | 1.855 |
| Stroebl whole condition | 12 | 0.350 | 0.130 | 0.185 | 0.615 | 0.209 |
| Stroebl unseen specimen | 30 | 0.349 | 0.126 | 0.131 | 0.248 | 0.126 |
| ISU short, held protocol group | 30 | 1.260 | 0.395 | 0.430 | 1.093 | 0.395 |
| ISU short, unseen specimen | 50 | 1.176 | 0.360 | 0.364 | 0.574 | 0.355 |
| ISU longer, held protocol group | 12 | 1.789 | 0.993 | 1.178 | 2.331 | 0.918 |
| ISU longer, unseen specimen | 50 | 1.871 | 0.708 | 0.721 | 0.902 | 0.707 |
| Bahrke unseen specimen | 12 | 0.900 | 0.708 | 0.698 | 1.026 | 0.710 |

Track B's paired median MAE difference versus fixed LR rounds to 0.000 pp in seven largest-cap panels. Stroebl whole-condition is +0.089 pp and Bahrke held-specimen +0.023 pp. At cap 50 in KIT it improves on frozen augmented GP in the held-condition panel by median 0.277 pp, and is worse by 0.591 pp in the fit-seen specimen panel. In KIT whole-condition, LR and Ridge α=1 each win the inner search 27 of 100 times, with the longer GP 14 times. Bahrke's Track B chooses persistence in 9 of 15 viable searches. The typical host fit/score step is milliseconds, with 0.07–0.09 seconds for the ten-candidate inner search and using one numerical compute thread. Times are hardware-specific. See the [selection counts at each split](<../../../Results/Tables/External_Validation/selection.csv>) and [timing records](<../../../Results/Tables/External_Validation/timings.csv>).

For KIT whole-condition, Track A LR median RMSE is 3.93 pp, signed error +0.23 pp and MAE IQR 1.70–3.01 pp. Track B gives 4.32 pp, +0.32 pp and 1.72–3.17 pp. On ISU short, held protocol groups, LR gives 0.51 pp RMSE and −0.04 pp signed error. On Stroebl whole-condition it gives 0.16 pp RMSE and +0.005 pp signed error. Bahrke Track B has a +0.61 pp median signed error at its small cap. Signed error is prediction minus observed value.

[Learning curves and split variability](<../../../Results/Figures/External_Validation/learning_curves.png>)

## Measurements, interval utility and robustness

**Ablations.** In KIT unseen specimens at 50, GP MAE is 2.071 pp on reference alone, 1.325 with planned protocol, 1.715 with measured prefix exposure, and 1.370 with both. This setting effect weakens under whole-condition holdout: reference GP gives 2.689 pp, logged prefix gives 2.638, planned inputs give 2.678 and all inputs give 3.080. The optional additions are not a consistent gain across external studies. The measured Stroebl surface temperature alone raises reference-GP MAE from 0.215 to 0.264 pp in the cap-30 specimen panel. In ISU longer, cap-50 specimen GP, adding the mid-Q(V) band changes 0.887 to 0.824 pp, while adding both gives 0.902. Bahrke's temperature-only and SOC-only GPs give 0.951 and 0.973 pp versus 0.897 for reference GP. These paired model ablations test predictive marginal utility under the observed designs, not causal sensor value or safety requirements.

**Intervals.** All cap-12 and cap-20 intervals are unbounded under 90% condition-ranked calibration. Representative clean Track B coverage and finite median width are KIT held conditions at 50, 93.5% and 33.20 pp; ISU short held group at 30, 94.6% and 2.39 pp with 87.1% simultaneous held-group coverage; ISU longer seen-condition specimens at 50, 91.7% and 4.75 pp; and Stroebl seen-condition specimens at 30, 93.8% and 0.61 pp. Representative values by case and group are in the [interval plot](<../../../Results/Figures/External_Validation/interval_reliability.png>).

**Input stress.** Stroebl's seen-condition Track B cap-30 MAE changes from 0.126 clean to 0.197 pp for 0.10% capacity noise and 0.347 pp for the alternating 0.25% issue bias. The corresponding clean-calibrated coverage changes from 93.8% to 81.8% and 43.3%. For ISU short held groups at cap 30, the same scenarios change median MAE from 0.395 to 0.413 and 0.458 pp. The 25% issue-loss scenario yields a median eligible forecast fraction of 71.5% in that ISU panel and 75.7% in the Stroebl cap-30 specimen panel. Scores on available cases can improve under missingness while the decision has less usable evidence. The perturbations apply only to inputs, preserving the recorded reference outcomes. They define no tolerances for the customer's hardware. [Measurement sensitivity](<../../../Results/Figures/External_Validation/measurement_stress.png>)

## Shadow shortening

At 95% threshold and a 0.5 pp guard, Track B median held-group clearance is 50.9% in short ISU at cap 30, with 28.4% abstention and 2.34 **reconstructed test-days** proposed per eligible case. The median worst-case false count is zero while the median upper condition-risk bound among groups with proposals is 35.3%. The ISU long specimen lane at cap 50 proposes 19.4% of cases and reports 42.8% abstention, 1.50 test-days per case and a 52.7% median upper condition-risk bound. Stroebl seen-condition specimens at cap 30 all clear in the clean median split, with zero observed false clearances and an upper bound of 17.1%. Its narrow high-retention distribution makes this policy diagnostic weak around the 95% acceptance boundary. Bahrke and the held-condition Stroebl and longer-ISU lanes cannot clear using a finite band at their budgets. KIT held-condition Track B has zero median clearance and 91.1% median abstention. For KIT in the same held-condition panel, the persistence point rule clears 78.6% in the median split, with 18 median false-or-unknown clearances. Physical continuation proposes zero shortenings.

The raw outcomes, worst-case missing-outcome counts, conditional and per-eligible bounds, and nominal versus recorded native time are in the [shadow table](<../../../Results/Tables/External_Validation/shadow_risk.csv.gz>). Median rates and upper bounds summarize paired replays. A median of zero adverse cases can coexist with adverse cases in some folds. The conditional risk plot uses replays that made proposals for both coordinates. Physical continuation has zero savings and no cleared-group risk denominator. The independent physical-validation requirement remains, with first-pass models and guards frozen before the validation cohort enrolls. [Risk-savings plot](<../../../Results/Figures/External_Validation/shadow_risk_savings.png>)

## F3 and F4

- **F3 condition selection.** At five observed labels on Stroebl stage 1, random, fixed maximin and GP-IVR yield 0.615, 0.469 and 0.514 pp mean held-condition MAE with approximately 377 cell-calendar days each. Held model variance drops by 31.4%, 45.5% and 40.4% respectively. At eight labels, random is best by observed MAE (0.373 vs 0.410 and 0.410) while its variance reduction is smaller. On Stroebl stage 2, all policies converge to 0.490 pp at five labels. Bahrke reaches 1.044 pp under all three at six labels. At five labels random achieves 0.971 pp and GP-IVR achieves 1.074 pp. The panels provide benchmark evidence for fixed space-filling and show that an integrated-variance gain does not reliably predict observed error improvement. [F3 results](<../../../Results/Tables/External_Validation/f3_results.csv>) · [F3 plot](<../../../Results/Figures/External_Validation/f3_resource_efficiency.png>)
- **F4 specimen allocation.** Two Stroebl stage-1 contrasts pass the distinct-prior and held-replicate screens, 100% versus 5% SOC at 10 °C and 45 °C. At budget 3, mean absolute error against the reserved two-cell contrast is 0.203 pp for approximately balanced allocation vs 0.194 pp for the shrunk variance rule. Prior-based standard errors are 0.194 and 0.190 pp, with equal 88.9% coverage of the noisy holdout contrast. Repeated allocations exhaust the same small observed replicate pools. This is insufficient to displace balanced replication. Bahrke and stage-2 Stroebl do not yield a donor contrast with a sufficiently differentiated variance prior under the fixed gate. The available triplicates can quantify repeatability and support future preregistered designs. Fixed treatment geometry for ISU remains gated. [F4 support](<../../../Results/Tables/External_Validation/design_support.csv>) · [F4 results](<../../../Results/Tables/External_Validation/f4_results.csv>) · [F4 plot](<../../../Results/Figures/External_Validation/f4_resource_efficiency.png>)
