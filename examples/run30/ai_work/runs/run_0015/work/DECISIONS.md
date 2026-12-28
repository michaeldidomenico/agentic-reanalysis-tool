# Methodological Decisions — run_0015 (Project 1808, NYCHA energy feedback)

Authority: `plan_text.md`. Everything below is either a plan requirement restated,
or a choice I made where the plan is silent/ambiguous. Column names are taken from
`work/compact_schema.json` and verified against `input/raw_data/nycha_energy.csv`.

## Data / structure
- **Single raw file** `nycha_energy.csv` (1,448,832 rows): columns `apartment_id`,
  `development`, `bedrooms`, `treatment`, `reading_datetime`, `cumulative_kwh`,
  `is_valid`. 196 apartments × 7,392 15-minute readings = 77 days (2018-08-01 to
  2018-10-16). No other data files exist.
- `bedrooms` is a zero-padded string (`'EF','02','03','04','05','06','07'`); read
  with `dtype=str` so `'03'` is not coerced to `3`.
- `treatment` is constant within apartment (unit-level randomization), 106 control
  / 90 treated.

## Derived variables
- **Energy use** is derived from the cumulative (odometer) `cumulative_kwh` readings
  exactly as the plan prescribes: `Y = kWh(t1) - kWh(t0)`.
- **Period endpoints** (plan Table 1):
  - baseline: 00:00 2018-08-01 → 00:00 2018-08-15 (14 days)
  - one week: 00:00 2018-08-22 → 00:00 2018-08-29 (7 days)
  - eight week: 00:00 2018-08-22 → 00:00 2018-10-17 (56 days)
- **Missing endpoints**: if the exact endpoint reading is invalid, `t0*` = first
  valid reading at/after period start and `t1*` = last valid reading at/before
  period end; `T* = t1* - t0*`, `Y* = kWh(t1*) - kWh(t0*)`, and the plan's
  `Y = Y* × (T / T*)` extrapolation is applied. Because the outcome is *average
  daily* use, this equals `Y* / (T* in days)` (the rescaling cancels). Decision:
  use `>= start` / `<= end` so a valid exact endpoint is used directly.
- **Invalid readings** (`is_valid == 0`, ~3.5% of rows) are treated as missing
  (plan "Data Exclusion": malfunctioning-sensor records handled like missing data).

## Baseline covariate
- Plan prescribes **day-level** baseline imputation: for a day with missing
  baseline energy, impute the mean of units of the same size in the same
  building/development with valid data that day, and create a missing indicator.
- Decision: compute each baseline day as the midnight-to-midnight odometer
  difference (00:00 day `d` → 00:00 day `d+1`); a day is "missing" if either
  endpoint reading is invalid. Missing days are imputed with the mean of valid
  units in the same `development` × bedroom-block (the finest building proxy
  available — the data have no building identifier below development).
- `baseline_energy_use` = mean of the 14 (observed + imputed) daily values.
- `baseline_imputed_indicator` = 1 if any of the 14 baseline days was imputed
  (24 of 196 units), else 0.

## Exclusions
- **75% rule (plan):** units must have `T* ≥ 0.75 × T` of the outcome period
  observed. In practice every unit exceeds 99.8% coverage in both periods, so this
  excludes 0 units; samples are identical (n = 196) for both outcomes.
- **Non-personalized-letter exclusion (plan):** cannot be implemented — the data
  contain no variable identifying how many personalized vs. non-personalized
  letters a unit received, nor a "missing more than two periods" flag. I therefore
  do not apply this exclusion and note it as an unobservable rule.

## Statistical model
- OLS (plan): `y ~ treatment + baseline_energy_use + baseline_imputed_indicator + C(block)`.
- **Block fixed effects:** the plan defines the randomization strata as
  *development × bedroom-size group* (Table 2 groups) and lists the missing-baseline
  indicator among the covariates `Z`. I therefore define the block as the
  `development × bedroom_block` interaction (28 blocks) and enter the missing
  indicator as a covariate. (The plan's parenthetical also appends "by missing
  baseline energy use" to the block; implementing that literally makes the missing
  indicator perfectly collinear with the block dummies. Sensitivity: the literal
  block gives treatment ≈ −4.20/−4.06 and an additive `development + bedroom_block`
  spec gives −4.23/−4.11 — all within ~0.05 kWh/day of the reported estimates, so
  the choice is immaterial.)
- **Bedroom blocks** (Table 2): 1 = {EF, 02, 03}; 2 = {04}; 3 = {05}; 4 = {06, 07}.
- **Variance estimator:** the plan explicitly requires **heteroskedasticity-robust
  HC2** standard errors; I use `cov_type="HC2"`. (The advisory `analysis_spec.json`
  says "nonrobust", but the plan text is authoritative and explicitly says HC2.)
- **Inference:** two-tailed tests; no multiple-comparison adjustment (plan states
  none is made for the two primary tests). Reported p-values are two-sided.
- Treatment is assigned at the unit level, so no clustering is used; HC2 handles
  residual heteroskedasticity.

## Estimands reported
- Two confirmatory estimands (plan RQ1 and RQ2): the ITT effect of the feedback
  letters on **average daily energy use (kWh/day)** in the one-week and eight-week
  outcome periods.
- Secondary/exploratory outcomes (by day, by week, by time of day, by temperature)
  are not reported: the plan does not specify their windows or models, and the
  "past the eight-week period" outcome is not estimable because the raw data end
  on 2018-10-16.

## Other
- `p_value` for both estimands underflows to `0.0` (|z| ≈ 39), reported as such.
- Unit of analysis = apartment; one row per unit per outcome.
