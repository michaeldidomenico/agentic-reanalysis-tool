# DECISIONS.md -- run_0016 (Project 1808, NYCHA energy-feedback letters)

This run is one independent analyst of the shared dataset / plan. Every choice
below is my own, defensible reading of `plan_text.md`. The advisory
`work/analysis_spec.json` was consulted as one reading but is not binding.

## 1. Data and structure
- Single file `input/raw_data/nycha_energy.csv`; real columns used:
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`. No invented columns.
- 196 units, each with a **complete** 15-minute grid from 2018-08-01 00:00 to
  2018-10-16 23:45 (7392 intervals). There are no missing timestamps; the only
  missingness is `is_valid == 0` (2.9% of rows), appearing as short intermittent
  gaps (max run 4 intervals), consistent with the plan's "malfunctioning
  sensors". Invalid rows repeat the previous cumulative value (odometer held
  flat).
- `bedrooms` is a string code (`EF/02/03/04/05/06/07`); the mixed-type warning
  from pandas is a read artifact -- all values are codes.
- `development` (1-7) is taken as the plan's "building"; there is no finer
  building field. Each development has 28 units.

## 2. Outcome derivation (energy use)
- The plan's estimator `Y = kWh(t1) - kWh(t0)` is implemented on the odometer
  readings via `cumulative_kwh`.
- Observation windows (plan Table 1): baseline Aug 1 - Aug 14
  (t0=Aug 1 00:00, t1=Aug 15 00:00, 14 days); one week Aug 22 - Aug 28
  (t0=Aug 22 00:00, t1=Aug 29 00:00, 7 days); eight weeks Aug 22 - Oct 16
  (t0=Aug 22 00:00, t1=Oct 17 00:00, 56 days).
- **Endpoint fallback / extrapolation** (plan "Transformations of Variables"): if
  the exact boundary reading is invalid, `t0*` = first valid reading at/after the
  period start, `t1*` = last valid reading at/before the period end. Total energy
  is rescaled as `Y = [cum(t1*) - cum(t0*)] * (T / T*)`, where `T*/T` is the
  observed-span availability fraction. Interior invalid readings do **not**
  affect the odometer difference (energy accrued during a gap is captured by the
  next valid reading), so they are ignored except when they invalidate an
  endpoint.
- For the eight-week period, `Oct 17 00:00` is not in the data; the last reading
  `Oct 16 23:45` is used as `t1*` and the total is rescaled by
  `T/T* = 56d / (55d 23h 45m)`.
- **Average daily** energy use = period total / number of days (7, 56, or 14),
  as specified by the plan ("aggregate energy use ... divided by the number of
  days").
- Derived outcomes are named `one_week`, `eight_week`, `week_1` ... `week_8`.

## 3. Baseline covariate and missing-baseline indicator
- Baseline daily energy for each of the 14 days (Aug 1-14) = cumulative
  difference between consecutive midnight readings; a day is "missing" if either
  of its two boundary readings is invalid.
- Missing baseline days are imputed (plan "Treatment of Missing Data") with the
  mean daily energy of **same-size units in the same building/development** for
  that same day; if an entire (development, bedrooms) cell is missing, the
  development mean is used. `baseline_avg` = mean of the 14 daily values.
- `baseline_missing` (the plan's "indicator for imputed baseline energy") = 1 if
  any baseline day was imputed. 24 of 196 units have this flag set.
- I did **not** define a day as missing merely because it contained a single
  intermittent invalid interval: with ~3% scattered invalids that would mark
  almost every day missing and render the indicator non-informative. Only
  boundary invalidity triggers imputation.

## 4. Statistical model
- Model: `Y ~ treatment + baseline_avg + baseline_missing + C(block)`, fitted by
  OLS with **HC2** heteroskedasticity-robust standard errors -- the variance
  estimator is stated explicitly in the plan.
- `block` = `development x bedroom_block` (plan Table 2: EF/02/03 -> 1, 04 -> 2,
  05 -> 3, 06/07 -> 4). This matches the plan's statement that randomization
  occurred within development-by-bedroom blocks, and matches the advisory spec's
  `fixed_effects = [development, bedroom_block]`.
- **Deviation, documented:** the plan's parenthetical defines `alpha_b` as
  "development by bedroom size group **by missing baseline energy use**". I kept
  the missing-baseline indicator as the planned *covariate* rather than also
  crossing it into the fixed effects, because entering it in both places makes
  the design matrix rank-deficient and creates absorbing single-arm blocks (I
  verified: crossing it in yields the same treatment estimate -4.209 with a
  SingularMatrixWarning). The chosen specification is uniquely identified and
  keeps every planned covariate and fixed effect.
- Two-tailed tests; thresholds 1%/5%/10%; **no** multiplicity adjustment (plan
  states none is made because only two primary tests are planned).

## 5. Sample and exclusions
- Invalid `is_valid==0` readings are excluded from all endpoint lookups.
- `>75% missing outcome` exclusion: implemented as `T*/T >= 0.75`. In practice
  no unit is dropped (minimum availability was 0.9985), so `n = 196` for every
  model.
- **Non-personalized-letter exclusions not applied.** The plan excludes units
  sent non-personalized letters (one-week) / more than two non-personalized
  letters (eight-week). The dataset contains no letter-type field and no unit
  has completely missing baseline data, so this rule cannot be operationalized
  from the raw data without arbitrary assumptions. It is therefore not applied
  to the primary models; the missing-baseline indicator is retained as the
  planned covariate instead. This is a documented deviation.
- Treatment retains both arms (90 treated / 106 control), so the ITT is
  identified.

## 6. Estimands reported
- **Primary 1**: one-week ITT effect on average daily energy use (kWh/day).
- **Primary 2**: eight-week ITT effect on average daily energy use (kWh/day).
- **Secondary/exploratory**: week-by-week ITT effects for weeks 1-8 (plan's
  "energy use ... by week"; attenuation over time). Each week fitted separately
  with the primary specification.
- The spec's "past the eight week outcome period" secondary is **not estimable**:
  the data end on Oct 16, 2018, with no post-period readings, so no result is
  fabricated for it. Morning/afternoon secondary outcomes were not produced
  (sub-day windows are not unambiguously defined and are exploratory).

## 7. Software
- `pandas` for I/O and reshaping, `statsmodels.formula.api.ols` with
  `cov_type="HC2"` for estimation. Script:
  `output/generated_code.py` (self-contained, run from anywhere).

## 8. Key results (for reference)
| outcome | estimate (kWh/day) | SE | p | n |
|---|---|---|---|---|
| one_week | -4.244 | 0.108 | <1e-300 | 196 |
| eight_week | -4.117 | 0.104 | <1e-300 | 196 |

Both primary effects are large and negative (treated units use less energy),
consistent with the raw control-minus-treated mean gap (~4.9 kWh/day) and with
per-development and per-bedroom-group contrasts.
