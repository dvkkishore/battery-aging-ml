# Condition selection and specimen allocation — results

On the KIT cycling matrix, fixed maximin and GP variance reduction had similar overall held-condition errors. The GP design removed more modeled variance at several budgets, with a small held-condition MAE advantage at the largest budget. On ten fixed KIT contrasts, historical variance weighting gave a modest improvement at intermediate budgets. Klick supports some balanced roles, with insufficient protocol-matched repeats or historical donors for a comparative variance-aware replay.

## Condition selection

The endpoint-complete cohort contains 46 of 48 KIT cycling conditions. P024 and P044 were removed before holdout assignment because they supplied one and two comparable outcomes, respectively. This excludes three missing outcomes and three observed outcomes in incomplete groups. All 32 paired partitions used the same warm-up and reserved conditions for each policy. The table averages replay metrics after the outcomes for each budget mature. MAE is in retention percentage points. Shaded bands in the figures show the 10th to 90th percentiles across replays.

| Runs | Random MAE | Fixed maximin MAE | GP variance reduction MAE | Random / fixed / GP prior variance removed |
|---:|---:|---:|---:|---|
| 10 | 4.576 | 4.576 | 4.576 | 52.9% / 52.9% / 52.9% |
| 14 | 4.603 | 4.161 | 4.404 | 63.2% / 66.7% / 67.8% |
| 18 | 4.470 | 4.214 | 4.150 | 72.0% / 76.7% / 77.7% |
| 22 | 4.081 | 3.905 | 3.916 | 79.3% / 83.9% / 84.2% |
| 26 | 3.880 | 3.729 | 3.679 | 85.0% / 88.4% / 88.7% |
| 30 | 3.703 | 3.548 | 3.578 | 90.0% / 92.2% / 92.2% |
| 34 | 3.659 | 3.651 | 3.568 | 93.8% / 94.7% / 94.8% |

- **Prediction efficiency.** The budget-normalized MAE area over 10–34 runs was 4.142 pp for random, 3.945 pp for maximin and 3.967 pp for GP variance reduction. At 34 runs, the GP improved over maximin by 0.083 pp on average and in 20/32 paired partitions. The median paired advantage was 0.009 pp. GP variance reduction reduced modeled uncertainty at 14 runs, where its held-condition MAE was higher than maximin's. Information gain and physical prediction error measure different outcomes.
- **Benchmark target.** At least one tested budget achieved the illustrative 3 pp MAE target in 14/32 random, 15/32 maximin and 16/32 GP partitions. The others stayed above it throughout the tested grid. The specimen savings needed to meet an engineering threshold remain unverified.
- **Delay.** At the decision to reach 34 committed runs, 26 outcomes were available in each arm. The modeled decision day moved from 98 to 119 across all three policies when a seven-day reporting delay was included. Matching on matured budget gave the same predictions in both scenarios. Delays affect when decisions can use results even when the acquired settings stay the same.
- **Resource units.** The comparison spans 280–952 nominal channel-days for acquired runs. It holds the number of cells used for validation fixed within each partition. This is a retrospective, capacity-constrained calendar with measured endpoint durations. Actual lab occupancy, parallelism and realized savings remain unmeasured.

[F3 resource curves](<../../../Results/Figures/Condition_Selection/f3_resource_efficiency.png>) · [Full F3 metrics](<../../../Results/Tables/Condition_Selection/f3_summary.csv>) · [Paired policy errors](<../../../Results/Tables/Condition_Selection/f3_paired.csv>) · [Target attainment](<../../../Results/Tables/Condition_Selection/f3_efficiency.csv>)

## Specimen allocation

The fixed KIT panel includes ten eligible contrasts and twenty target conditions. Each replay uses the same measured pilot, repeat and reserve assignment for both policies. The prior uses twenty-six other complete KIT conditions, with six or seven donors per temperature. The two omitted contrasts involve P024 and P044 and fail the matched triplicate screen. Each table row summarizes 64 paired assignments using the same physical cell pool.

| Runs | Balanced MAE (pp) | Shrunk-variance MAE (pp) | Balanced / shrunk model-based SE (pp) | Balanced / shrunk reserve coverage |
|---:|---:|---:|---|---|
| 20 | 1.194 | 1.194 | 0.751 / 0.751 | 79.2% / 79.2% |
| 25 | 1.137 | 1.105 | 0.701 / 0.669 | 80.3% / 80.6% |
| 30 | 1.078 | 1.022 | 0.650 / 0.615 | 81.1% / 80.9% |
| 35 | 1.019 | 0.994 | 0.592 / 0.572 | 81.1% / 80.9% |
| 40 | 0.973 | 0.973 | 0.531 / 0.531 | 80.9% / 80.9% |

- **Allocation efficiency.** Average MAE over the 20–40 run budget range was 1.079 pp for balanced allocation and 1.051 pp for the shrunk prior. At 30 runs the latter improved average MAE by 0.056 pp, with improvement in 39/64 assignments. It lowered the modeled contrast SE and left some low-priority contrasts with fewer repeats. At 40 runs both policies exhausted the same pool and converged.
- **Uncertainty.** At 30 runs the nominal 90% intervals for differences of new cell measurements were 3.269 pp wide for balanced and 3.204 pp for the variance policy on average. Both covered about 81% of reserve contrasts. The fitted cell-variance prior supplies a ranking and undercovered these measured differences. The reserved outcomes are one cell per condition and provide noisy validation contrasts. Shared equipment, uncertainty in donor variances and any donor-to-target shift remain relevant.
- **Klick readiness.** The day-60 chamber DoD pairs at 25 °C and 40 °C have three cells per arm but only one and two complete same-temperature donor groups. The calendar temperatures each have six day-289 outcomes, split into two incompatible schedules of three each. A schedule-aligned temperature comparison has three cells per arm and no donor conditions. Direct two-pilot variance updating leaves zero selectable repeats after holding out a reference in these triplicates. The RT screen also provides insufficient matched donor support. The deliverable includes the balanced role feasibility and the excluded variance-aware configurations.

[F4 resource curves](<../../../Results/Figures/Specimen_Allocation/f4_resource_efficiency.png>) · [Full F4 metrics](<../../../Results/Tables/Specimen_Allocation/f4_summary.csv>) · [Paired allocation differences](<../../../Results/Tables/Specimen_Allocation/f4_paired.csv>) · [Klick feasibility records](<../../../Results/Tables/Specimen_Allocation/f4_klick_feasibility.csv>)

## Interpretation boundary

All reported errors and coverage describe repeated retrospective partitions. The number of replays exceeds the number of independent campaigns. Neither condition holdouts nor reserved repeat cells separate every thermal system or storage block. Donor outcomes in F4 were treated as already available, although historically they came from the same KIT campaign. The screened cohort selects for outcome availability. These results establish matched-budget behavior on the submitted benchmark under the declared assumptions. Prospective effects on occupied channels, cost, test duration and specimen consumption remain unverified.
