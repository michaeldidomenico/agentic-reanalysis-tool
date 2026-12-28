# Methodological Decisions -- run_0001

Project 1808: "Using social norms to decrease energy use in public housing" (NYCHA).
Analyst: independent run_0001. The analysis plan (`plan_text.md`) is the authority;
the deterministic `analysis_spec.json` was treated as advisory. This file records
every choice the plan left ambiguous or silent.

## 1. Data source and structure
- Single raw file: `input/raw_data/nycha_energy.csv`, 1,448,832 rows, 196 apartments
  (`apartment_id`), 7 developments, columns: `apartment_id`, `development`,
  `bedrooms`, `treatment`, `reading_datetime`, `cumulative_kwh`, `is_valid`.
- `cumulative_kwh` is an odometer-style reading at 15-minute intervals, exactly
  7,392 readings per apartment (77 days x 96 intervals), 2018-08-01 00:00 through
  2018-10-16 23:45.
- `bedrooms` is a zero-padded string code (`EF`, `02`, `03`, `04`, `05`, `06`, `07`).
  It was read with `dtype=str` to preserve the codes (pandas otherwise emits a
  mixed-type warning and may coerce codes).

## 2. Exclusion of malfunctioning-sensor records
- The plan says to exclude records attributed to malfunctioning sensors, examined
  blind to treatment. The data ship a ready-made `is_valid` flag (0/1); see
  `analysis_spec.json` exclusion rule `is_valid == 0`.
- Inspection: every `is_valid == 0` row is a *flat* reading (identical to the
  previous cumulative value; `diff == 0`), i.e. a stuck sensor. These are treated
  as **missing** and dropped before endpoint determination (50,686 rows; 1,398,146
  valid rows remain).
- No further distribution-based outlier trimming was applied: the valid 15-minute
  increments are tight (mean 0.183 kWh, sd 0.010) with no extreme values, and the
  plan leaves the exact criterion to the analyst. Documented as a deliberate choice.

## 3. Outcome construction (primary)
- Energy use over an observation period = `cumulative_kwh` at the last valid
  reading at/before the period end minus `cumulative_kwh` at the first valid
  reading at/after the period start (the plan's endpoint rule).
- **Average daily** energy use = period energy / observed span in days. This is
  algebraically identical to applying the plan's `Y = Y* x (T/T*)` extrapolation
  and then dividing by the number of period days, because the extrapolation factor
  is exactly (period days / observed days). So the `T/T*` scaling is applied
  implicitly and exactly.
- Observation windows (plan Table 1):
  - Baseline: 2018-08-01 00:00 to 2018-08-15 00:00 (14 days).
  - One week: 2018-08-22 00:00 to 2018-08-29 00:00 (7 days).
  - Eight week: 2018-08-22 00:00 to 2018-10-17 00:00 (56 days).
- Endpoint availability: all 196 units have valid readings spanning each period
  (coverage >= 0.9985 of the window), so the endpoint rule engages only for
  sub-day boundary gaps and effectively no unit needs the extrapolation.

## 4. Baseline covariate and missing-baseline handling
- Plan: baseline is average daily energy use Aug 1-14, 2018; days with missing
  baseline data (including excluded sensor data) are imputed with the mean of
  units of the same size in the same building (or development if none), and a
  missing indicator is set to 1 for those units.
- No building identifier is available, so "same building" was operationalised as
  **same development**; "same size" as **same `bedrooms` code**.
- Implementation: per unit and per baseline calendar day, daily energy =
  `cum(midnight d+1) - cum(midnight d)`. A day is missing when the unit lacks a
  valid midnight reading at either boundary. Missing unit-days (49 unit-days
  across 24 units) were imputed with the same-development/same-bedrooms day mean
  (fallback: development mean, then sample mean). `baseline_energy_use` is the
  mean of the 14 (observed or imputed) daily values.
- `baseline_imputed_indicator` = 1 if the unit had **any** imputed baseline day
  (24 units), else 0. The plan mentions a per-day indicator but the model uses a
  single "indicator for missing baseline energy use", so the per-day flags were
  collapsed to one unit-level indicator, as the model requires.
- This day-level baseline correlates 0.9994 with the simpler period-endpoint
  baseline (max difference 1.35 kWh/day), so the choice does not materially move
  results; the day-level version was chosen because it exercises the plan's
  imputation mechanism and gives the missing indicator real variation.

## 5. Bedroom blocks and fixed effects
- Bedroom blocks (plan Table 2): block 1 = EF / 02 / 03; block 2 = 04;
  block 3 = 05; block 4 = 06 / 07.
- Plan's block fixed effect `alpha_b` = "development by bedroom size group by
  missing baseline energy use". The plan is internally inconsistent here: `Z`
  already contains a missing-baseline indicator, so a full
  development x bedroom x missing block would be collinear with it.
- Resolution (matching the advisory spec, which lists `development` and
  `bedroom_block` as fixed effects and `baseline_energy_use` /
  `baseline_imputed_indicator` as covariates): fixed effects =
  **`C(development)*C(bedroom_block)`** (full interaction, i.e. the development x
  bedroom-size randomization block), with `baseline_imputed_indicator` entering as
  an additive covariate. This avoids collinearity and keeps treatment identified
  from within-block variation.

## 6. Model and inference
- OLS via `statsmodels.formula.api.ols` with **HC2** heteroskedasticity-robust
  standard errors, per the plan.
- Parameter of interest: coefficient on `treatment` (ITT).
- Two-tailed tests; 95% confidence intervals from `conf_int()`. No multiple-
  comparison adjustment (plan: only two primary tests, first week nested in eight
  weeks).
- `baseline_imputed_indicator` was included in the formula only because it is
  non-constant here (24 units = 1); if it had been constant it would have been
  dropped (documented in code).

## 7. Analytic-sample (coverage) filter
- Plan: exclude units with missing data for more than 75% of the outcome period,
  evaluated separately per research question. Applied as coverage >= 0.75 using
  observed span / period length. **No unit failed** the filter for any outcome
  (minimum coverage 0.9985), so all 196 units are analysed for every estimand.
- Plan's exclusion of units sent non-personalised letters (or controls with
  missing data) is not applicable: the data contain no letter-type field and no
  unit required baseline imputation severe enough to trigger it.

## 8. Secondary outcomes
- Plan lists secondary outcomes over shorter periods (day, morning/afternoon, by
  week) and past the eight-week period. Concrete operationalisations chosen:
  - First day (Aug 22, 2018).
  - Each of the eight post-letter weeks (Aug 22 - Oct 16).
  - "Morning/afternoon within-day" splits were **not** produced: the plan gives
    them only as examples ("e.g.") and no canonical cut-point, so the by-week set
    was used as the representative shorter-period secondary analysis.
- **Post-eight-week outcome: not estimable.** The raw data terminate at
  2018-10-16 23:45 while the eight-week window ends 2018-10-17 00:00, so there is
  no post-period data. Reported with null estimate/SE/p/CI and n_analytic = 0
  rather than fabricated.

## 9. Results summary (ITT on kWh/day; HC2 SE)
- One week: -4.24 (SE 0.11), p < 1e-300.
- Eight weeks: -4.12 (SE 0.10), p < 1e-300.
- Effects are large and negative: the letter group used ~4 kWh/day less than
  controls, roughly stable across all eight weeks (no visible attenuation).

## 10. Deliberate non-choices (plan silence)
- No additional covariate adjustment beyond `baseline_energy_use` (and the
  missing indicator): the plan specifies exactly these.
- No dependence/clustering of SEs across units (each unit is one observation;
  HC2 requested).
- No winsorising/trimming of outcomes.
