# Knowledge reuse and nonlinear comparators — results

The approved data did not support a matched estimate of transfer to an unseen chemistry. Within KIT, a warm-source prior reduced cold-target error, especially with four target fit labels. Reversing the direction slightly increased mean error relative to the same shrinkage without a source prior. On the original limited-data evaluation cohorts, reference-only Linear Regression had lower mean MAE than the tested Random Forest, gradient boosting and small MLP. Results use observed reference outcomes and are retrospective.

## Cross-chemistry contract screen

The warm cycling screen included 72 KIT and 24 Klick specimens. Restricting to nominal 1C/1C and a full operating window left six cells in two conditions in each dataset. The table counts observed outcomes and the number of treatment groups they cover.

| Landmark and elapsed horizon | KIT warm | Klick warm | KIT shared regimen | Klick shared regimen |
|---|---:|---:|---:|---:|
| Day 28 ±10, +21 ±3 days | 69 / 23 | 7 / 3 | 6 / 2 | 0 / 0 |
| Day 28 ±10, +42 ±3 days | 64 / 23 | 7 / 3 | 6 / 2 | 0 / 0 |
| Day 119 ±15, +42 ±3 days | 49 / 17 | 10 / 4 | 0 / 0 | 6 / 2 |

All 24 warm Klick cells had an eligible origin for all three screens. The warm KIT roster had 71 eligible at the early origins and 57 at the late origin. The seven early matched Klick cells all used 2C charge and 2C discharge, outside the KIT cycling range of up to 1.67C charge and 1C discharge. In the 21-day screen they had actual origin ages of 18.84–28.99 days and realized delays of 19.04–21.11 days. At the late shared-regimen window, the six Klick cells split 3/3 by temperature. Only one condition and three comparable target labels would remain after a whole-condition holdout, and none of the six nominally matched KIT cells has the requested outcome. These counts fail the inherited sodium-ion evaluation target floor. Comparable elapsed time also leaves different reference currents, cutoffs and aging duties. [Specimen-level screen](<../../../Results/Tables/Knowledge_Reuse/cross_chemistry_eligibility.csv>) · [Support table](<../../../Results/Tables/Knowledge_Reuse/cross_chemistry_support.csv>) · [Gate outcomes](<../../../Results/Tables/Knowledge_Reuse/cross_chemistry_gates.csv>)

sodium-ion evaluation remains the applicable sodium-ion forecasting evidence. On its separate chamber +30 ±12-day contract, persistence scored 0.508 pp MAE (23 cells), reference LR 0.569 pp and augmented GPR 0.804 pp. Those models used Klick-only labels from the same protocol. The sparse RT and calendar arms and CID-linked or uncertain stops do not provide additional matched transfer outcomes. [sodium-ion evaluation results](<../Limited_Data_Measurements_and_Decisions/Results.md>)

## Matched source reuse within KIT

Each direction assessed 72 physical cells from 24 held target conditions. Cold had 70 measured outcomes with `P024_1` and `P024_3` missing, and warm had 71 with `P044_2` missing. The two opposite source regimes provided 71 and 70 measured labels respectively. Caps include target fitting and calibration. The numbers are mean specimen MAE in retention percentage points across eight draws, each covering all four held folds.

| Direction | Target cap (fit + calibration) | Persistence | Source only | Target LR | Target zero prior | Source assisted | Target GP | Assisted minus zero prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Warm → cold | 6 (4 + 2) | 10.710 | 4.531 | 7.331 | 6.120 | 4.465 | 5.800 | −1.656 |
| Warm → cold | 10 (7 + 3) | 10.710 | 4.531 | 6.262 | 5.202 | 4.502 | 4.931 | −0.700 |
| Warm → cold | 14 (9 + 5) | 10.710 | 4.531 | 5.510 | 4.808 | 4.528 | 4.707 | −0.280 |
| Warm → cold | 18 (9 + 9) | 10.710 | 4.531 | 5.510 | 4.808 | 4.528 | 4.707 | −0.280 |
| Cold → warm | 6 (4 + 2) | 4.856 | 4.054 | 1.556 | 2.377 | 2.392 | 1.739 | +0.015 |
| Cold → warm | 10 (7 + 3) | 4.856 | 4.054 | 1.567 | 1.842 | 2.015 | 1.451 | +0.173 |
| Cold → warm | 14 (9 + 5) | 4.856 | 4.054 | 1.591 | 1.660 | 1.839 | 1.385 | +0.180 |
| Cold → warm | 18 (9 + 9) | 4.856 | 4.054 | 1.591 | 1.660 | 1.839 | 1.385 | +0.180 |

At cap 6, warm → cold improved over zero-prior shrinkage in 8/8 draws, with paired differences from −2.797 to −0.702 pp. At cap 18 it improved in 7/8 draws with differences from −0.791 to +0.343 pp. Cold → warm worsened in 7/8 draws at cap 18, with differences from −0.022 to +0.763 pp. Its cap-6 effect was small and changed sign under equal-condition weighting (−0.162 pp). The cap-18 equal-condition differences were −0.306 pp for warm → cold and +0.035 pp for cold → warm. The draws share assessment specimens, so the counts and ranges describe split sensitivity. [Paired error deltas](<../../../Results/Tables/Knowledge_Reuse/reuse_deltas.csv>)

Source-only forecasts beat persistence in both directions. Moving from source-only to source-assisted changed the cold-target MAE by just −0.066 pp at cap 6 and −0.003 pp at cap 18. Seventeen of 70 scored cold cells had origin retention outside the warm-source range. Their source-only MAE was 5.452 pp, versus 4.235 pp for the 53 inside. At cap 18, cold-target source assistance had worse RMSE than target GP (7.397 vs 6.642 pp) and overpredicted by 1.299 pp on average. In the warm target it underpredicted by 1.301 pp. Both shift direction and metric affect the interpretation. [Held-out forecasts](<../../../Results/Tables/Knowledge_Reuse/reuse_predictions.csv>) · [Source fits](<../../../Results/Tables/Knowledge_Reuse/reuse_source_models.csv>)

| Finite 90% interval at cap 18 | Cold coverage / mean width | Warm coverage / mean width |
|---|---:|---:|
| Persistence, target-calibrated | 91.6% / 55.34 pp | 89.8% / 23.84 pp |
| Source-only point fit, target-calibrated | 90.5% / 36.82 pp | 91.4% / 16.59 pp |
| Target LR, target-calibrated | 91.4% / 36.49 pp | 93.3% / 17.80 pp |
| Target zero prior, target-calibrated | 90.7% / 37.58 pp | 89.3% / 16.65 pp |
| Source assisted, target-calibrated | 91.8% / 33.80 pp | 92.1% / 15.49 pp |
| Target GP, target-calibrated | 92.3% / 28.71 pp | 93.7% / 17.77 pp |
| Target GP, native | 80.4% / 12.37 pp | 80.1% / 5.30 pp |

Below cap 18 the prescribed split calibration rank is unattainable. At 18 the width is driven by the largest of nine condition residuals. Native GP intervals are much narrower and cover about 80% in both directions at this cap. The same two sets of cells exchange roles between directions, so these are dependent benchmark results. Chamber effects, lot effects and prospective training chronology remain unresolved. [Learning and uncertainty metrics](<../../../Results/Tables/Knowledge_Reuse/reuse_learning.csv>) · [Target roles](<../../../Results/Tables/Knowledge_Reuse/reuse_manifest.csv>)

![Thermal source reuse MAE and paired effects](<../../../Results/Figures/Knowledge_Reuse/thermal_transfer.png>)

Each ribbon shows the 10th–90th percentiles of paired MAE differences over the eight development draws. Negative differences favor reuse over the equal-strength zero-prior fit.

## Nonlinear models on the original limited-data evaluation roles

Mean MAE in retention pp across eight draws with 225 measured assessment cells in 76 KIT conditions. Each budget includes calibration. Persistence, LR and augmented GP are the original limited-data evaluation results. LR, RF, boosting and MLP use the same three reference features.

| Budget | Persistence | Reference LR | Augmented GP | Random Forest | Gradient boosting | Small MLP |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 5.631 | 3.944 | 5.789 | 6.114 | 5.014 | — |
| 20 | 5.631 | 3.120 | 4.342 | 3.922 | 4.298 | — |
| 30 | 5.631 | 2.592 | 3.757 | 3.260 | 3.896 | — |
| 40 | 5.631 | 2.493 | 3.238 | 2.971 | 3.887 | — |
| 50 | 5.631 | 2.383 | 2.914 | 2.849 | 3.725 | 3.489 |

At 50, Random Forest, boosting and MLP exceeded LR's mean MAE by 0.466, 1.342 and 1.105 pp. Random Forest beat LR in one of eight draws there. Boosting and MLP did so in zero. MLP showed no convergence warning in the 40 fits. Its Windows mean MAE was 3.494 pp, versus 3.489 pp in the published Linux run. The largest individual point forecast difference was 1.297 pp, consistent with the sensitivity of the optimizer to numerical differences. The ranking and empirical coverage agreed. The high-cap RF mean was 0.065 pp below the augmented GP with a different measurement budget. LR remained below both. [Matched metrics and paired deltas](<../../../Results/Tables/Knowledge_Reuse/nonlinear_learning.csv>) · [Verification receipt](<../../../Data/Validation/Linux_Receipts/Knowledge_Reuse.txt>)

| Budget 50 | RMSE (pp) | Signed error (pp) | Empirical calibrated coverage | Mean width (pp) |
|---|---:|---:|---:|---:|
| Reference LR | 4.705 | −0.155 | 94.4% | 28.45 |
| Augmented GP | 5.433 | +0.424 | 93.3% | 28.85 |
| Random Forest | 5.633 | +0.192 | 94.9% | 31.20 |
| Gradient boosting | 6.265 | +0.050 | 93.8% | 32.69 |
| Small MLP | 6.085 | −0.054 | 94.4% | 33.41 |

RF, boosting and MLP used only scalar measurements. Their calibrated bands were wider than LR's at cap 50. At 12 and 20 the calibrated bands are unbounded under the declared allocations. All models were fixed before this comparison. The findings apply to these configurations on these data and do not rank arbitrary tree or neural architectures. [Nonlinear forecasts](<../../../Results/Tables/Knowledge_Reuse/nonlinear_predictions.csv>) · [limited-data evaluation calibration and references](<../Limited_Data_Measurements_and_Decisions/Protocol.md>)

![Nonlinear benchmark on the limited-data evaluation label budgets](<../../../Results/Figures/Knowledge_Reuse/nonlinear_comparison.png>)

## Computational and measurement implications

On one CPU thread in the Debian QEMU guest, median target fits took 3.4 ms for source assistance, 11.3 ms for target LR and 19.7 ms for target GP. One-time source fits took 6.3 and 35.8 ms. Median nonlinear fits were 172 ms for boosting, 347 ms for Random Forest and 437 ms for the MLP. Median assessment plus calibration took 5–11 ms across thermal arms and 32–74 ms across nonlinear arms. These exclude data loading and describe the emulated test environment. All measured forecast comparisons used protocol-matched cutoff capacities. [Source reuse costs](<../../../Results/Tables/Knowledge_Reuse/reuse_costs.csv>) · [Nonlinear costs](<../../../Results/Tables/Knowledge_Reuse/nonlinear_costs.csv>) · [Methodology compatibility](<Compatibility.md>)

The strongest supported options remain persistence and reference-only LR for comparison, with GP and source priors as conditional challengers. The benchmark gives no estimate of sensor tolerances for new models or physical test savings. The applicable measurement and risk evidence remains measurement robustness evaluation and shadow-shortening evaluation. [limited-data and robustness benchmarks test-rig implications](<../Limited_Data_Measurements_and_Decisions/Measurement_Implications.md>) · [limited-data and robustness benchmarks shadow-mode findings](<../Limited_Data_Measurements_and_Decisions/Results.md>)
