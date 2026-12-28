# Methodological Decisions -- run_0012 (project 1808, NYCHA energy feedback)

The analysis plan (`plan_text.md`) is the authority. Anything it fixes explicitly I
followed exactly; everything below is a choice I made where the plan was silent,
vague, or not operationalizable with the provided data. All choices are also
summarized in each result object's `decision_notes`.

## Data & parsing
- Single raw file: `input/raw_data/nycha_energy.csv`, 1,448,832 rows = 196
  apartments x 7,392 fifteen-minute timestamps, so the panel is structurally
  complete; missingness is encoded, not dropped rows.
- `bedrooms` is read as **string** (`dtype={"bedrooms": str}`). The raw file holds
  exactly seven values (`EF, 02, 03, 04, 05, 06, 07`) matching plan Table 2. Reading
  the column with default inference produces a spurious extra level because pandas
  coerces the mixed column; `dtype=str` reproduces the plan's coding.
- `development`, `bedrooms`, `treatment` are constant within apartment (verified),
  so all modelling is at the unit level (n = 196; 90 treated, 106 control).
- Cumulative `cumulative_kwh` readings are monotonic increasing per apartment for
  all valid rows (0 negative first differences), i.e. a clean odometer, so period
  energy use is a simple subtraction of endpoint readings.

## Malfunctioning-sensor exclusion
- Plan: exclude malfunctioning-sensor records; excluded records are treated the same
  as missing. Implemented as `is_valid == 0` -> `cumulative_kwh` set to missing
  (50,686 of 1,448,832 readings, ~3.5%, uniformly spread across times and units).
- Plan also says to examine the blind energy distribution for additional exclusion
  criteria. I inspected the cumulative series: all valid increments are
  non-negative and there are no negative/zero-meter faults, so **no additional
  exclusion criterion** was imposed beyond `is_valid`.

## Outcome construction (primary periods, plan Table 1)
- Energy use over a period `Y = cum(t1*) - cum(t0*)` with:
  - `t0*` = first valid reading at/after 00:00 of the first day of the period;
  - `t1*` = latest valid reading at/before 00:00 of the day after the last day.
  - `T*` = observed span `t1* - t0*` in days.
- Plan rescaling `Y = Y* * (T / T*)` applied for all units (factor 1 when the exact
  endpoints are valid). Average daily energy use = `Y / T` = `Y* / T*`.
- The eight-week stop 00:00 Oct 17 does not exist in the data (last timestamp is
  2018-10-16 23:45), so the latest-valid-prior rule always yields a T* a few minutes
  short of 56 days; the rescaling handles this.
- Periods: one week = Aug 22-28 (7 d); eight weeks = Aug 22-Oct 16 (56 d).
- Secondary (exploratory) periods computed the same way: first day = Aug 22 (1 d);
  late period = weeks 5-8, Sep 19-Oct 16 (28 d).

## Baseline covariate (plan "Treatment of Missing Data")
- Baseline period Aug 1-Aug 14 -> 14 daily values, each = cum(midnight d+1) -
  cum(midnight d).
- A baseline day is **missing** when either of its two midnight boundary readings is
  invalid.
- A missing day is imputed with the mean daily energy use of units of the **same
  size (bedrooms) in the same building (development)** for that day; if that cell
  has no valid units, the development-level mean is used (plan fallback). 24 of 196
  units had >=1 imputed baseline day.
- `baseline_energy_use` = mean of the 14 (possibly imputed) daily values.
- Plan creates a missing indicator *per baseline day*. The model statement uses a
  single "indicator for missing baseline energy use", so I collapse to one
  **overall** indicator `baseline_imputed = 1` if any baseline day was imputed.
  (A per-day set of indicators would be collinear with the block fixed effects and
  is not implied by the model equation.)

## Block fixed effects
- Plan: randomization blocks = **development x bedroom size group**; bedroom groups
  are plan Table 2 (`EF/02/03 -> 1`, `04 -> 2`, `05 -> 3`, `06/07 -> 4`).
- I define the fixed effects as the full interaction `development x bedroom_block`
  (28 non-empty cells) via `C(fe_block)`.
- The plan's parenthetical "(development by bedroom size group by missing baseline
  energy use)" is ambiguous. Because the imputed-baseline indicator is *also*
  entered as a separate covariate `Z`, folding it into the block dummies would make
  the design rank-deficient (the indicator is a function of the block). I therefore
  keep it as a separate covariate, which matches the model equation and leaves the
  treatment coefficient identified. One block (development 7 x group 3) is
  control-only; it is absorbed by its dummy and does not affect identification since
  other blocks contain both arms.

## Model & inference
- `smf.ols(y ~ treatment + baseline_energy_use + baseline_imputed + C(fe_block))`.
- Variance estimator: **HC2** heteroskedasticity-robust, exactly as the plan
  states. (The advisory `analysis_spec.json` says "nonrobust"; the plan is the
  authority and explicitly requires HC2, so HC2 is used.)
- 95% CI from the model's t-based `conf_int()`. Two-tailed tests; no multiple-
  comparison adjustment (plan states none, two planned tests).

## Analytic sample / exclusions
- Per period, units with `T*` < 75% of the nominal period length are excluded
  (plan). For this dataset no unit falls below 75% in any period, so n = 196 for
  every estimand. The separate "same units across both periods" sensitivity
  restriction is a sensitivity check, not the primary analysis, so it is not
  applied to the primaries.
- Plan's exclusion of units sent non-personalized letters (one-week) and units sent
  >2 non-personalized letters (eight-week) requires letter-type fields that are
  **absent** from the raw data, so it could not be operationalized and is not
  applied. Documented as a data-availability limitation.
- Treatment retains both levels (90/106) in every fitted model.

## Estimands reported
- Two primary (confirmatory) estimands: one-week and eight-week average daily
  energy use (RQ1, RQ2).
- Two secondary/exploratory estimands (plan's "shorter periods"/attenuation):
  first-day (Aug 22) and weeks 5-8 (Sep 19-Oct 16). The plan's "past the eight-week
  outcome period" is not computable because the data end exactly at the eight-week
  stop.

## Software
- Python 3, pandas, statsmodels (`smf.ols`, `cov_type="HC2"`). Final script:
  `output/generated_code.py`; results: `output/results.json`.
