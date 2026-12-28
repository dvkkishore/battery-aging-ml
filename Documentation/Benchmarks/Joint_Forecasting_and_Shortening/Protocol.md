# Joint forecasting, measurement and shadow shortening — experimental protocol

## Forecast and role manifest

| Item | Definition |
|---|---|
| Outcome | early forecasting benchmark capacity retention in percent of baseline. Issue at the actual comparable checkup near day 7. Forecast a further 21 wall-clock days, with ±3-day outcome matching tolerance. Exclude the final manual check. Timing mismatch in the matched labels remains present. |
| Development budget | limited-data evaluation caps of 12, 20, 30, 40 and 50 measured specimens, with proper-fit and calibration allocations of 8/4, 13/7, 20/10, 27/13 and 34/16. One specimen per development condition. Fit and calibration use distinct condition labels. |
| Assessment | Exact limited-data evaluation five whole-condition holdouts and eight nested development draws. Each draw uses 228 held issue-eligible cells in 76 conditions, with 225 measured outcomes. Cell roles follow the archived manifest. Selected outcomes with no comparable follow-up remain unknown. |
| Primary estimators | Persistence carries forward the origin reading. Reference LR uses baseline Ah, elapsed days at issue and origin retention. Augmented GPR uses these three plus assigned condition and available throughput and thermal summaries. Fixed limited-data evaluation Matérn-3/2 length 2.5 and normalized noise variance 0.15. Fit preprocessing and estimator only on proper-fit cells using the recorded measurements. |
| Reduced-input comparison | Refit all nine measurement robustness evaluation GP arms on the same limited-data roles and limited-data evaluation fixed kernel. Test each on recorded inputs and the combined profiles. Keep limited-data evaluation's fixed settings so the limited-budget comparison does not inherit fold-specific tuning from larger development sets. An ablation that removes the reference group still follows the common issue-availability gate. |
| Clean reproduction | Recalculate all 27,360 limited-data evaluation predictions and intervals, including unknown outcomes and GP-native bands. Reconcile against the clean receipt to 1e-8 pp. Use only split-calibrated bounds for shadow clearance. |

[early forecasting benchmark prediction contract](<../Early_Aging_Forecasting/Protocol.md>) · [limited-data evaluation and measurement robustness evaluation contracts](<../Limited_Data_Measurements_and_Decisions/Protocol.md>) · [Exact limited-data evaluation specimen roles](<../../../Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv>)

## Measurement replay

Apply every measurement robustness evaluation single-factor input family and level to the three primary estimators. Preserve the measurement robustness evaluation sign convention, seed family for each held fold, random masks across levels and rounding definitions. Pair each of the eight development draws with the original stress realization at index `draw modulo number_of_realizations`. This preserves all eight noise and mask draws, balances signs and matches perturbations across budgets and models for a given draw. The paired replay does not estimate separate development-by-perturbation variance components. The same issue-loss mask applies to both outage profiles.

| Combined profile | Applied edits, in order |
|---|---|
| Capacity stack | Independent noise at 0.10% reading SD on baseline and origin Ah, coherent origin bias at magnitude 0.25% of reading, linear drift at magnitude 0.50% per 28 days, 10 mAh rounding, then timestamp rounding in 6-hour steps. Origin and baseline are recombined into retention after the Ah edits. |
| Instrument stack | Capacity stack, then thermal bias at magnitude 0.50 °C, throughput gain at magnitude 10%, and 25% random masking of the two optional exposure summaries together. |
| Issue outage | Instrument stack plus separate 25% random loss of the latest required reference. Forecast and bound are unusable on masked specimens. |
| Issue outage with matched calibration | Same assessment measurements and point forecasts as issue outage. Replay the same error pattern on the separate original calibration specimens with independent random samples. Exclude unusable calibration residuals. Keep training, calibration labels and development allocations fixed. |

For combined cases the signed effects use the same sign within a draw, alternating across draws. The perturbation streams are independent by component and by assessment/calibration role. Clock rounding affects the elapsed-age input. The original issue point and matched outcome remain fixed. Median imputation for optional summaries uses the original proper-fit set only. The recorded and every other stress profile use the same frozen calibration residuals as measurement robustness evaluation. The measurement robustness evaluation illustrative 0.25 and 0.50 pp criteria apply to a worst-paired-draw 90th-percentile forecast or label shift, with full forecast availability required. These are engineering sensitivity settings.

On a separate axis replay all original measurement robustness evaluation baseline/follow-up label errors while holding clean point predictions, bands and actions fixed. Score forecast/label shift, empirical coverage and disagreements at all four policy thresholds. Use zero guard for the disagreement audit. This does not resolve latent true capacity. Label errors are isolated from the input perturbation stacks.

## Calibration and shadow decisions

Use the limited-data evaluation 90% symmetric split rule, one absolute residual per calibration condition. Its order statistic is `ceil(0.90 * (n + 1))`. With fewer than nine usable calibration conditions the interval is unbounded, including when otherwise planned measurements are lost. Measure marginal coverage and width on observed cells with finite bands and report the fraction of all eligible assessment cells receiving such a band.

Apply the exact shadow-shortening evaluation thresholds (85%, 90%, 95%, 98%) and guard allowances (0, 0.5, 1, 2, 4, 8 pp) to all clean and combined settings and to one nominated level per isolated input family for the three primary arms. Every bound policy proposes shortening only when the lower endpoint minus the guard reaches the threshold. It continues for a finite upper endpoint below threshold and abstains otherwise. The latest comparable reference and a finite band are prerequisites. Abstention and low-performance continuation both imply physical continuation. The uncalibrated persistence point rule provides a shadow comparator at zero guard. Always continue is the physical reference. [Exact anchor levels and recipes](<../../../Results/Tables/Test_Shortening/Joint_Forecasting_and_Shortening/scenario_manifest.json>)

Each threshold and guard is scored once per model, scenario and development draw. Report both assumptions for unknown outcomes among proposed clearances, with counts and fractions at cell and condition level and one-sided 95% exact binomial bounds. Conditional risks are undefined without clearances. Bounds are descriptive only when treated as if the corresponding units were independent. Draws reuse cells and conditions and are never pooled as new validation units. Nominal exposure-days are 21 times proposed clearances. The observed-duration proxy uses measured remaining durations only. Real exposure, rig cost and schedules stay outside this replay.

## Evidence boundary

All forecasts and reference outcomes derive from the approved KIT processed-results receipt. joint forecasting and shortening evaluation modifies existing measurements for sensitivity analysis rather than generating aging histories. The benchmark fits retrospectively with historical labels from the same campaign, including labels later than the common prediction origin. A prospective policy requires matured prior-campaign training labels, available calibration and a later independent confirmation stage. The split bands and simulated measurement errors do not establish installed-rig accuracy or physical savings. Measurement research · Decision framework
