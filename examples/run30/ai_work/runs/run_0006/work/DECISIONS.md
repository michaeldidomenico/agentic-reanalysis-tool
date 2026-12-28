# Methodological Decisions — run_0006

Project 1808 (OES): "Using social norms to decrease energy use in public housing"
(NYCHA energy-feedback letters). Independent analyst run. The analysis plan
(`plan_text.md`) is the source of truth; below I record every choice the plan left
open, plus how I resolved genuine ambiguities.

## Data and verification
- **File / columns.** Single raw file `input/raw_data/nycha_energy.csv` with columns
  `apartment_id, development, bedrooms, treatment, reading_datetime, cumulative_kwh,
  is_valid`. Verified against `work/compact_schema.json`; no invented columns.
- **Unit of analysis.** 196 apartments (`apartment_id`), 7 developments. Timestamps
  are a complete 15-minute grid: 77 days × 96 = 7,392 rows per unit, 0 duplicates.
- **Bedroom codes.** The `bedrooms` column mixes int-like (`3`) and zero-padded
  (`03`) values. I normalised `"3" -> "03"` before mapping to blocks.
- **Span.** Data run 2018-08-01 00:00 through 2018-10-16 23:45. The eight-week
  outcome period (Aug 22 – Oct 16) is fully covered; there is **no data past the
  eight-week period**, so the plan's secondary "past the eight week outcome period"
  estimand is **not estimable** and is not reported.

## Outcome construction (primary)
- **Cumulative → energy use.** WEM readings are cumulative kWh. For a period I take
  `Y* = kWh(t1*) − kWh(t0*)` and `T* = t1* − t0*` in days, then
  **average daily energy use = Y* / T***. This equals the plan's missing-endpoint
  formula `Y = Y* × (T/T*)` divided by the period length `T`, so it is the plan's
  "average daily energy use" and directly handles missing endpoints.
- **Endpoints.** `t0*` = first valid reading **at/after** 00:00 of the first day;
  `t1*` = last valid reading **at/before** 00:00 of the day **after** the last day.
  The plan's clean case places endpoints exactly on these boundaries. Because all
  timestamps exist, this yields the exact boundary reading when valid and the
  nearest valid reading otherwise. Note the file ends at 2018-10-16 23:45 (no
  00:00 Oct 17 reading), so the eight-week `t1*` is 23:45 Oct 16 (T* ≈ 55.99 d);
  the plan's missing-endpoint rule covers this case.
- **Period definitions.** Baseline = Aug 1–14 (14 d). Primary: one week = Aug 22–28
  (7 d); eight weeks = Aug 22–Oct 16 (56 d). The eight-week boundary is Oct 17 00:00.
- **Secondary periods.** I report the eight individual weeks (Aug 22–28, Aug 29–Sep 4,
  …, Oct 10–16) as the plan's pre-specified "by week" attenuation analysis. No other
  secondary outcome (day-level, morning/afternoon, by temperature) was computed: the
  data have no temperature column, and daily-level models were not part of the
  confirmatory plan. These weekly results are labelled SECONDARY.

## Exclusions and missing data
- **Sensor malfunction.** I exclude `is_valid == 0` records (50,686 of 1,448,832
  rows, ~3.5%; ~258 per unit). The plan says to exclude malfunctioning-sensor
  records and treats excluded observations as missing; `is_valid` is the
  deterministic flag provided, so I use it. (The advisory `analysis_spec.json` also
  specifies `is_valid == 0`.)
- **Effect of exclusions on the cumulative outcome.** Invalid rows are scattered
  individual 15-minute readings, not whole days. Because the outcome is a difference
  of cumulative readings, interior invalid readings do **not** affect `Y*`; only an
  invalid endpoint matters, in which case the nearest valid reading is used. So the
  `is_valid` filter mainly affects endpoint selection.
- **75% coverage rule.** I exclude units with `T* < 0.75 × T` for the period of
  interest. All 196 units pass for every period (minimum coverage ≈ 99.9% for eight
  weeks and ≈ 99.8% for a week). The analytic sample is therefore period-specific in
  principle but identical (n = 196) in practice.
- **Baseline-day imputation + missing indicator.** The plan imputes missing baseline
  **days** with the same-size/same-building mean and flags them. No unit is missing
  an entire baseline day (the timestamp grid is complete; only scattered readings are
  invalid), so no day-level imputation is triggered and
  `baseline_imputed_indicator` is **constant zero** for all units. A constant term is
  perfectly collinear with the intercept, so it is **dropped** from the model rather
  than forced (the advisory spec lists it, but it carries no information here).
  Consequently the block fixed effect reduces to development × bedroom group.

## Model specification
- **Primary model.** `avg_daily_kwh ~ treatment + baseline_avg_daily_kwh + C(block_id)`,
  where `baseline_avg_daily_kwh` is the same endpoint-based average daily energy over
  Aug 1–14 and `block_id = development × bedroom_block` (the missing-baseline stratum
  is constant). This implements the plan's
  `Y_ib = β0 + β1 T_ib + π'Z_ib + α_b + ε_ib`.
- **Standard errors.** **HC2 heteroskedasticity-robust** SEs, exactly as the plan
  states ("Heteroskedasticity robust (HC2) standard errors will be used"). Note the
  advisory spec's `vcov_type` field said "nonrobust", but its own `notes` say HC2;
  I follow the **plan's explicit HC2** requirement.
- **Fixed effects.** Block fixed effects (development × bedroom group) entered as
  dummies via `C(block_id)`. Randomisation was within block, so treatment varies
  within blocks and β1 is identified.
- **Inference.** Two-tailed tests; `p` from the t distribution with model residual
  df; 95% CI from `model.conf_int()`. No multiple-comparison adjustment (plan says
  none, two primary tests).
- **Software.** `statsmodels` OLS (`smf.ols`) with `cov_type="HC2"`.

## Choices where the plan is silent / ambiguous
1. **Invalid records == missing.** Plan groups "excluded observations and missing
   data" together; I set invalid readings to NaN.
2. **Endpoint inclusivity.** "Following"/"prior to" the boundary is ambiguous; I use
   inclusive selection at the boundary (first ≥ start, last ≤ boundary), which
   reproduces the plan's exact endpoints in the clean case.
3. **Missing-baseline indicator.** Definitions range from "any invalid reading in
   baseline" (would be 1 for all 196 units) to "a fully missing baseline day" (0 for
   all). Either way it is constant; I adopt the day-level definition (the plan's
   literal wording) and drop the term.
4. **Secondary scope.** I restrict secondary reporting to the eight weekly periods;
   non-estimable or data-unavailable secondary outcomes are documented, not invented.

## Result snapshot (ITT, kWh/day, HC2)
| Outcome | Estimate | SE | p | n |
|---|---|---|---|---|
| One week (primary) | −4.24 | 0.10 | 8.2e−90 | 196 |
| Eight weeks (primary) | −4.11 | 0.10 | 4.3e−91 | 196 |
| Weeks 1–8 (secondary) | −4.05 … −4.24 | 0.10–0.12 | all < 1e−77 | 196 |

Raw (unadjusted) differences are ≈ −4.88 (one week) and ≈ −4.75 (eight weeks);
adjusting for baseline energy and block fixed effects shifts them to ≈ −4.24 and
≈ −4.11. Baseline average daily use differs only slightly by arm (≈ −0.7 kWh/day),
consistent with randomisation within blocks.
