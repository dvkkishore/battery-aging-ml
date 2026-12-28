# Early aging forecasting — results

The augmented Gaussian process reduced specimen-holdout MAE from 5.631 pp for persistence to 1.195 pp. For whole-condition holdouts its MAE was 2.126 pp, close to the 2.131 pp of reference-only Linear Regression. The latter had slightly lower equal-condition MAE, 2.184 pp versus 2.264 pp. The experiment gives both a simple reference-based challenger and evidence that the extra inputs can help a nonlinear model on familiar conditions.

## Cohort and timing

- 228 primary KIT cells reached the baseline and day-7 eligibility checks. The forecast origin was 6.991–7.122 days after baseline. All 225 observed outcomes matched the next protocol check, 20.767–20.899 days after the actual cutoff. Every selected reference row has timestamp origin code 1, which the publisher defines as an exact timestamp match. The outcome ranged from 60.46% to 99.59% of baseline. The 12 auxiliary P000 configurations and all final manual references were excluded.
- Outcomes were present for 48/48 calendar, 141/144 cycling and 36/36 profile cells. The three early losses were P024_1 and P024_3 (0 °C cycling, publisher code `dSoc+ err`) and P044_2 (25 °C cycling, `dQ+ err`). All three had only the two qualifying early visits. The observed-outcome rate was 225/228 (98.7%). Errors below describe that observed subset and cannot quantify forecast performance on early stops. P024 contributes one scored cell to condition summaries.
- All 180 cycling/profile specimens supplied temperatures from completed operating segments. The 48 calendar cells had no eligible operating segments for this temperature summary. The model receives assigned temperature separately and imputes missing values within the fit fold. The operating discharge counter was available at both references for all 228.
- The specimen assessment contained 74–76 scored cells per fold, with 112–113 proper-training cells. For 223/225 scored assessment cells, another labeled cell at the condition remained in proper training. The other two cases came from incomplete replication and calibration assignment. The whole-condition assessment contained 40–51 scored cells in 14–17 complete held-out conditions per fold, with 138–146 proper-training cells. [Eligibility](<../../../Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv>) · [Manifest](<../../../Results/Tables/Early_Aging_Forecasting/split_manifest.csv>)

## Point forecasts

Each cell below gives MAE / RMSE / signed error in percentage points. Positive signed error means predicted retention was too high. Each row represents 225 held-out cells per regime. The two deterministic baselines use the same inputs in both arms.

| Model | Input arm | Specimen holdout | Whole-condition holdout |
|---|---|---:|---:|
| Persistence | Both | 5.631 / 8.654 / +5.631 | 5.631 / 8.654 / +5.631 |
| Linear trend | Both | 5.007 / 7.496 / −4.195 | 5.007 / 7.496 / −4.195 |
| Linear Regression | Reference | 1.995 / 4.364 / +0.006 | 2.131 / 4.423 / −0.169 |
| Linear Regression | Conditions + exposure | 2.237 / 3.889 / +0.003 | 3.106 / 4.843 / −0.222 |
| Ridge Regression | Reference | 1.994 / 4.360 / +0.007 | 2.181 / 4.461 / −0.138 |
| Ridge Regression | Conditions + exposure | 2.284 / 3.932 / +0.008 | 2.778 / 4.791 / −0.598 |
| Gaussian Process Regression | Reference | 1.922 / 3.857 / +0.017 | 2.182 / 4.211 / −0.136 |
| Gaussian Process Regression | Conditions + exposure | 1.195 / 2.407 / +0.011 | 2.126 / 4.138 / +0.319 |

[Full metrics](<../../../Results/Tables/Early_Aging_Forecasting/metrics.csv>) · [MAE plot](<../../../Results/Figures/Early_Aging_Forecasting/comparison_mae.png>) · [Fold metrics](<../../../Results/Tables/Early_Aging_Forecasting/metrics_by_outer_fold.csv>)

### Error analysis

- The two-point trend reduced average error relative to persistence but underestimated retention by 4.195 pp on average. Its short early slope is a weak assumption over the next 21 days. Persistence consistently overestimated retention over this horizon.
- Adding assigned conditions and exposure lowered specimen-holdout GP MAE by 0.727 pp and improved equal-condition error in 54/76 conditions. On whole-condition holdouts the pooled GP improvement was 0.057 pp, while equal-condition MAE increased by 0.023 pp. The added inputs also increased pooled MAE for both linear models in both regimes. These comparisons evaluate the added inputs jointly.
- Cycling accounted for the largest errors. In whole-condition assessment the augmented GP MAEs for calendar, cycling and profile were 0.263, 3.115 and 0.735 pp. Reference-only Linear Regression gave 0.645, 2.978 and 0.792 pp. The augmented GP overpredicted the held-out 0 °C cycling cell P023_2 by 23.20 pp (86.79% versus 63.60%), and the other P023 repeats by 15.51–17.31 pp. Mean bias conceals these individual errors. [Aging-family metrics](<../../../Results/Tables/Early_Aging_Forecasting/metrics_by_age_mode.csv>) · [Paired conditions](<../../../Results/Tables/Early_Aging_Forecasting/paired_condition_differences.csv>) · [Largest errors](<../../../Results/Tables/Early_Aging_Forecasting/largest_errors.csv>) · [Error plot](<../../../Results/Figures/Early_Aging_Forecasting/errors_by_aging_mode.png>)
- Inner tuning chose the upper GP length-scale candidate in 13 of 16 fold-by-input combinations. This is evidence about the tested grid and suggests sensitivity to the declared smoothness range. [Tuning results](<../../../Results/Tables/Early_Aging_Forecasting/tuning.csv>)

## Predictive intervals

The nominal level was 90%. The table shows selected rows. Full results include interval scores and all baseline and model arms.

| Regime | Model and interval | Cell coverage | All observed cells in condition | Mean width (pp) |
|---|---|---:|---:|---:|
| Specimen | Persistence, calibrated | 95.6% | — | 46.64 |
| Specimen | Augmented GP, calibrated | 91.1% | — | 7.04 |
| Specimen | Augmented GP, native | 92.0% | — | 8.10 |
| Whole condition | Reference Linear Regression, calibrated | 97.3% | 97.4% | 30.10 |
| Whole condition | Augmented GP, calibrated | 91.6% | 88.2% | 18.79 |
| Whole condition | Augmented GP, native | 83.1% | 78.9% | 9.79 |

The whole-condition calibration used only 12–13 condition scores per fold, with the maximum score determining each band. Empirical point coverage of 91.6% for the calibrated augmented GP corresponds to 67/76 conditions with all observed cells covered. The native GP intervals are shorter and show a larger coverage shortfall on that regime. Sensor repeatability and independent-campaign calibration remain outside these estimates. [All interval metrics](<../../../Results/Tables/Early_Aging_Forecasting/interval_metrics.csv>) · [Coverage and width plot](<../../../Results/Figures/Early_Aging_Forecasting/interval_coverage.png>)

## Limits of this evidence

Cells share a campaign and thermal equipment. Holding out a nominal condition separates its three original cell assignments from fitting, tuning and calibration. Other conditions can share temperature levels, hardware and time, so neither regime validates a new thermal block, lot, campaign, or battery design. The metrics are descriptive for these paired partitions. The two regimes use the same scored cells and different training sizes, and their estimates are dependent. Elapsed time at issue is an admissible observation and could also capture the study's checkup scheduling.

All day-7 forecasts would have been issued on 20 October 2022 and the scored outcomes arrived on 9–10 November UTC in the released clock. Fitting uses matured labels from other cells retrospectively. The inputs obey each cell's cutoff. Live model training by the issue date remains unverified. Reference release latency, independent repeatability and the customer's action tolerance were unavailable. The same measured baseline anchors the origin and outcome ratios, so baseline error can affect both. The intervals target future observed reference retention.
