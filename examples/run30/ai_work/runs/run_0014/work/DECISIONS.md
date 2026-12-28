# Methodological Decisions -- run_0014 (OES project 1808 reanalysis)

Scope: one independent reanalysis of the NYCHA energy-feedback study. The analysis
plan (`plan_text.md`) is the authority. Everything below is either an **explicit**
plan requirement or a decision I made where the plan is silent/ambiguous. Explicit
requirements are labelled (plan); the rest are labelled (decision).

## 1. Data and structure
- Single raw file `input/raw_data/nycha_energy.csv`, read once. Columns verified
  against `work/compact_schema.json`: `apartment_id`, `development`, `bedrooms`,
  `treatment`, `reading_datetime`, `cumulative_kwh`, `is_valid`. No column names
  were invented.
- The data are a **complete 15-minute grid**: 196 apartments x 7392 timestamps
  (2018-08-01 00:00 to 2018-10-16 23:45) = 1,448,832 rows. All units belong to one
  of 7 developments (28 units each); `treatment` is a unit-level 0/1 indicator
  (106 control, 90 treatment). `bedrooms` is a string code (`EF`,`02`)...('07`).
- (decision) `bedrooms` was forced to string dtype on read to avoid pandas mixed-type
  inference; one spurious integer `3` seen under default inference does not exist in
  the string read and was not a real category.
- (plan) `cumulative_kwh` is a cumulative "odometer" reading. Energy use over a period
  is the difference of endpoint readings.

## 2. Observation periods (plan Table 1; explicit)
- Baseline: t0 = 2018-08-01 00:00, t1 = 2018-08-15 00:00 (14 days).
- One week: t0 = 2018-08-22 00:00, t1 = 2018-08-29 00:00 (7 days).
- Eight week: t0 = 2018-08-22 00:00, t1 = 2018-10-17 00:00 (56 days).

## 3. Outcome construction (plan "Transformations of Variables"; explicit)
For each unit and period:
1. Restrict to valid readings (`is_valid == 1`). (decision: invalid readings are
   dropped and treated identically to missing data, per the plan's statement that
   "Excluded observations and missing data are treated the same way".)
2. `t0*` = first valid reading at/after `t0`; `t1*` = last valid reading at/before `t1`.
3. `Y* = cumulative_kwh(t1*) - cumulative_kwh(t0*)`, `T* = t1* - t0*`.
4. Extrapolate to the full period: `Y_total = Y* * (T / T*)` with `T = t1 - t0`.
5. Outcome = `Y_total / days` (average daily kWh). (plan: "dividing aggregate energy
   use by the number of days in the outcome period".)

- (decision) I used **at/after** for `t0*` and **at/before** for `t1*` so that an
  exact endpoint reading, when present and valid, is used directly (extrapolation
  factor = 1). The plan describes t0* as the first reading "following" the start and
  t1* as the latest reading "prior to" the end; the inclusive form is the natural
  discretisation and is immaterial here because endpoint readings exist for almost
  every unit at every 15-minute boundary.
- (decision) The eight-week `t1` (2018-10-17 00:00) is one 15-minute grid point past
  the last data row (2018-10-16 23:45), so `t1*` is the last valid reading on/before
  it and the T/T* factor is ~1.0007 at most.

## 4. Invalid sensor readings (plan "Data Exclusion"; explicit + decision)
- 50,686 of 1,448,832 readings (3.50%) have `is_valid == 0`. Every invalid reading has
  `cumulative_kwh` equal to the previous value (flat odometer), i.e. the interval's
  consumption is unrecorded. All invalid readings were removed before endpoint
  selection (decision consistent with the plan's exclusion rule and the advisory spec).
- No unit is missing more than 25% of readings, and no unit/day has zero valid readings.
- (decision) The plan says the exclusion threshold would be determined by inspecting the
  (treatment-blind) distribution of energy use. I did not add any additional
  distributional outlier exclusion beyond `is_valid == 0`, because the data already
  carry an explicit validity flag and no obvious extreme-value rule was specified.

## 5. Analytic sample / 75% rule (plan "Treatment of Missing Data"; explicit)
- A unit is included for a given outcome period when `T* >= 0.75 * T`.
- Result: **all 196 units qualify for both primary periods** (minimum observed
  fraction is 0.9985 for the one-week period). The 75% rule therefore binds for no
  unit, and the one-week and eight-week samples are identical (n = 196).

## 6. Baseline covariate and missing-baseline indicator (plan; explicit + decision)
- Baseline covariate = average daily energy use over 2018-08-01..2018-08-14, computed
  exactly as the outcomes (Section 3).
- (decision) A unit is flagged `baseline_imputed_indicator = 1` when its observed
  baseline span is shorter than the full baseline period (`T* < T`), i.e. when an
  endpoint reading had to be extrapolated. **3 units** are flagged (each is exactly
  15 minutes short of the full 14-day baseline).
- (decision) The plan's day-level mean-imputation by same-size/same-building neighbours
  and the 1st/99th-percentile bounding imputation were **not triggered**: no unit is
  missing an entire baseline day, so there was nothing to impute at the daily level.
  The only baseline "missingness" is the 15-minute endpoint gap handled by the plan's
  own extrapolation formula.

## 7. Block fixed effects (plan "Statistical Models"; explicit)
- Plan: block FE = development x bedroom-size group x missing-baseline energy use.
- (decision) Bedroom groups follow plan Table 2: efficiency/studio/1-bedroom
  (`EF`,`02`,`03`) = block 1; 2-bedroom (`04`) = 2; 3-bedroom (`05`) = 3;
  4/5-bedroom (`06`,`07`) = 4.
- Implementation: a single categorical `block` = development x bedroom group x
  missing-baseline flag, entered as `C(block)`; 31 distinct blocks.
- (decision) Because the missing-baseline flag is one of the block dimensions, it is
  already absorbed by the block fixed effects. Adding it a second time as a standalone
  covariate (as the plan's `Z` vector also lists it) is not identified and produces a
  rank-deficient design. It is therefore represented once, through the blocks. I
  verified the four alternative parameterisations (indicator in the block only,
  indicator as a covariate only, neither, both) all give treatment estimates within
  0.006 kWh/day of each other, so the choice is immaterial.

## 8. Model and inference (plan; explicit)
- Primary model: `outcome ~ treatment + baseline_avg + C(block)`, fitted by OLS
  (`statsmodels.formula.api.ols`).
- Standard errors: **HC2 heteroskedasticity-robust** (explicit).
- Tests: two-tailed; p-values from the t distribution with the model residual df.
  No multiple-comparison adjustment (explicit: only two planned tests).
- Parameter of interest: ITT coefficient on `treatment` (kWh/day).

## 9. Reported estimands
- Two **primary** estimands: one-week and eight-week average daily energy use.
- Seven **exploratory** estimands: weekly effects for weeks 2-8, to characterise
  attenuation over time (plan "Exploratory Analysis" explicitly anticipates examining
  attenuation over time and shorter time periods). Week 1 is not repeated because it
  equals the one-week primary analysis.
- (decision) The plan's secondary "past the eight-week outcome period" is **not
  estimable**: the raw data end at 2018-10-16 23:45, exactly the end of the eight-week
  period, so no post-period data exist.
- (decision) The plan's "units sent non-personalized letters / controls with >2 missing
  periods" exclusions are **not applicable**: the raw data contain no field identifying
  whether a household received a personalized letter, so the rule cannot be applied.

## 10. Sensitivity analyses not run (and why)
- (decision) The plan's sensitivity checks (harmonise the one- and eight-week samples,
  include non-personalized-letter units, bound-impute missing/excluded data at the
  1st/99th percentile) were not produced as separate result objects. The two primary
  samples are already identical (all 196 units in both), so the sample-harmonisation
  check is degenerate; the non-personalized-letter check is impossible (no field); and
  the percentile bounding affects only the <=15-minute endpoint gaps already corrected
  by the extrapolation, so it cannot materially change the estimates.

## 11. Descriptive check (not a formal estimate)
Unadjusted average daily energy use: baseline control 21.36 vs treatment 20.66
kWh/day; one week control 21.12 vs treatment 16.24; eight weeks control 20.67 vs
treatment 15.93. The adjusted ITT effects (-4.24 and -4.11 kWh/day) correspond to
roughly a 20% reduction and are far above the plan's ~2.5% cost-effectiveness
threshold, and are stable across all model parameterisations checked.
