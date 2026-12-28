# Methodological Decisions -- Run 0010

Project 1808: "Using social norms to decrease energy use in public housing"
(energy-feedback letters). This file records every choice made where the
analysis plan was ambiguous, silent, or required interpretation. Items that the
plan states explicitly are marked **[plan]**.

## 1. Data and file
- **[plan]** Single raw file `input/raw_data/nycha_energy.csv`, 1,448,832 rows,
  columns: `apartment_id, development, bedrooms, treatment, reading_datetime,
  cumulative_kwh, is_valid`.
- **[plan]** 196 units, 7 developments (28 units each), 7 bedroom codes
  (`EF, 02, 03, 04, 05, 06, 07`). Each unit has a complete 15-minute grid of
  7,392 readings from 2018-08-01 00:00 to 2018-10-16 23:45.
- `bedrooms` was read as a string so the code values (`EF`, `02`, ...) are
  preserved. The compact schema reported it as int64 (leading zeros dropped);
  the raw CSV is authoritative and string-typed.

## 2. Energy-use construction (endpoint differencing)
- **[plan]** Energy over a period is `Y = cum(t1) - cum(t0)` where
  `t0 = 00:00` of the first day and `t1 = 00:00` of the day after the last day.
  Observation windows used:
  - Baseline: 2018-08-01 00:00 to 2018-08-15 00:00 (14 days)
  - One week: 2018-08-22 00:00 to 2018-08-29 00:00 (7 days)
  - Eight week: 2018-08-22 00:00 to 2018-10-17 00:00 (56 days)
- **[plan]** Missing/invalid endpoints: `t0*` = first valid reading at/after the
  start, `t1*` = last valid reading at/before the stop; observed energy is
  rescaled to the full period by `Y = Y* x (T / T*)`, which assumes the average
  rate over the observed span equals the average over the whole period.
- Average daily energy use = period total / number of days (14, 7, 56).
- **Decision (sensor validity):** a reading with `is_valid == 0` is treated as
  missing/excluded, exactly as the plan's "excluded observations and missing
  data are treated the same way" rule requires. Empirically, invalid readings
  always carry the same `cumulative_kwh` as the preceding reading (a stalled
  sensor; the 15-minute increment is 0), so they never advance the odometer.
- **Decision (endpoint inclusivity):** the reading exactly at the stop instant
  is used when valid; otherwise the latest valid reading strictly before the
  stop is used. This matches the plan's `t1` definition and its fallback rule.

## 3. Baseline covariate and missing-baseline indicator
- **[plan]** The baseline covariate is unit-level average daily energy use over
  Aug 1-14, 2018 (`baseline_energy_use`).
- **Decision (imputation):** the plan's day-level imputation (mean of same-size
  same-building units) is a no-op in this dataset: every unit-day has at least
  82 of 96 valid readings and no unit-day is entirely missing, so no baseline
  day required imputation. The baseline covariate is therefore computed directly
  by endpoint differencing.
- **Decision (missing indicator):** `baseline_imputed_indicator` is set to 1 for
  a unit if its baseline endpoints required adjustment, i.e. the exact reading
  at 2018-08-01 00:00 or 2018-08-15 00:00 was invalid (`t0* != start` or
  `t1* != stop`). This yields 3 units flagged (apartments 27, 48, 62), giving a
  non-degenerate indicator. This is the most literal non-degenerate reading of
  "an indicator for imputed baseline energy use".

## 4. Bedroom blocks
- **[plan]** Table 2 grouping: block 1 = `EF`/`02`/`03` (efficiency, studio,
  1BR); block 2 = `04` (2BR); block 3 = `05` (3BR); block 4 = `06`/`07`
  (4BR/5BR). Implemented as `bedroom_block` in {1,2,3,4}.

## 5. Statistical model
- **[plan]** `Y_ib = b0 + b1*T_ib + pi*Z'_ib + alpha_b + e_ib` with
  `T` = `treatment`, `Z'` = baseline energy use + missing-baseline indicator,
  `alpha_b` = block fixed effects.
- **Decision (block definition):** the plan defines the block as
  "(development by bedroom size group by missing baseline energy use)". I
  implemented `block_id = development x bedroom_block x baseline_imputed_indicator`
  as a single categorical fixed effect (31 realised cells). Because the
  missing-baseline indicator is constant within a block, it is collinear with
  the block fixed effects; the plan's separate `Z'` indicator is therefore
  absorbed by the block FE and is **not** added as a second, duplicate term.
  This keeps the design matrix full rank (rank 33 = 33 columns).
  - Robustness: replacing the block with the pure randomization block
    (`development x bedroom_block`, 28 cells) plus an additive missing-baseline
    covariate changes the estimates only in the 3rd decimal
    (one-week -4.2395 vs -4.2335; eight-week -4.1075 vs -4.1047), so the
    conclusion is invariant to this interpretation.
- **[plan]** Variance estimator: heteroskedasticity-robust **HC2**
  (`cov_type="HC2"`).
- **[plan]** Two-tailed tests; 1% / 5% / 10% thresholds; 95% confidence intervals.
- **[plan]** Estimand: the average intent-to-treat (ITT) effect `b1` of being
  mailed the feedback letter(s).
- **Decision (p-value):** statsmodels' robust `pvalues` underflow to 0 for these
  large t-statistics, so the two-sided p-value is recomputed as
  `2 * t.sf(|t|, df_resid)` (e.g. 5.4e-88 for the one-week effect).

## 6. Analytic sample / exclusions
- **[plan]** Exclude units with valid data covering < 75% of the outcome period
  (`T* >= 0.75 * T`). Here the maximum gap between consecutive valid readings is
  75 minutes, so every unit covers ~100% of every window; **no unit is dropped**
  by this rule and `n_analytic = 196` for both primary outcomes.
- **Decision (letter-based exclusions):** the plan also excludes units sent
  non-personalized letters (one-week) or >2 non-personalized letters (eight-week),
  and control units with missing data. The dataset contains no letter-content or
  per-mailing missingness fields, so this exclusion cannot be operationalised and
  is not applied; it is noted here rather than invented.
- **Decision (shared sample):** the primary samples are already identical (196
  units in both windows), so the plan's "same units for both questions"
  sensitivity check is trivially satisfied and not reported separately.
- Treatment retains both levels (90 treated / 106 control).

## 7. Outcomes reported
- **Primary (confirmatory):**
  1. One-week ITT effect on average daily energy use (Aug 22-28, 2018).
  2. Eight-week ITT effect on average daily energy use (Aug 22 - Oct 16, 2018).
- **Secondary (exploratory):** the plan's secondary outcome "energy use ...
  by week" is operationalised as the same model fitted to average daily energy
  use for each of the eight 7-day weeks of the eight-week window (weeks 1-8).
  Week 1 (Aug 22-28) coincides with the one-week primary window, so its estimate
  equals the one-week primary estimate by construction.
- **Not reported:** "past the eight-week outcome period" (the data end at
  2018-10-16 23:45, so no post-eight-week window exists) and "morning/afternoon"
  (the plan gives no window definition; any split would be arbitrary).
- No multiple-comparison adjustment (plan: only two primary tests, first week
  embedded in the eight weeks).

## 8. Results summary (kWh/day; negative = energy reduction)
| Outcome | Estimate | SE (HC2) | 95% CI | p | n |
|---|---|---|---|---|---|
| One week | -4.2395 | 0.1031 | [-4.4415, -4.0375] | 5.4e-88 | 196 |
| Eight week | -4.1075 | 0.0986 | [-4.3008, -3.9142] | 8.5e-89 | 196 |
| Week 1 | -4.2395 | 0.1031 | [-4.4415, -4.0375] | 5.4e-88 | 196 |
| Week 2 | -4.0809 | 0.1090 | [-4.2946, -3.8672] | 6.0e-82 | 196 |
| Week 3 | -4.1587 | 0.1207 | [-4.3954, -3.9221] | 1.0e-76 | 196 |
| Week 4 | -4.1035 | 0.1191 | [-4.3369, -3.8702] | 9.3e-77 | 196 |
| Week 5 | -4.0839 | 0.1071 | [-4.2939, -3.8740] | 4.1e-83 | 196 |
| Week 6 | -4.0404 | 0.1090 | [-4.2539, -3.8268] | 2.4e-81 | 196 |
| Week 7 | -4.0861 | 0.1106 | [-4.3028, -3.8694] | 3.9e-81 | 196 |
| Week 8 | -4.0671 | 0.1050 | [-4.2728, -3.8613] | 3.8e-84 | 196 |

The intervention is associated with roughly a 4 kWh/day (about 19-20%)
reduction in average daily energy use, essentially constant across the eight
weeks of the outcome period (no detectable attenuation).
