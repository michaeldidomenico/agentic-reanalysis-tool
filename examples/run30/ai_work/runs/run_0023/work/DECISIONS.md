# Methodological Decisions -- run_0023

Project 1808, "Using social norms to decrease energy use in public housing" (NYCHA).
This file records every choice I made that the analysis plan (`plan_text.md`) did
not fully specify. The plan is the source of truth; where the plan is explicit I
followed it exactly.

## Data

- **File:** `input/raw_data/nycha_energy.csv` (1,448,832 rows, 196 apartments).
- **Columns used (all real, verified against `compact_schema.json`):**
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`.
- Each apartment has 7,392 rows = 77 days x 96 fifteen-minute intervals
  (2018-08-01 00:00 through 2018-10-16 23:45), a complete regular grid.
  `cumulative_kwh` is monotonically non-decreasing per unit (odometer-like), so
  total energy over a window = difference of the two endpoint readings.

## Analysis unit and outcome (plan-specified)

- Level of analysis: **apartment (unit)**, as required for the primary model.
- Energy use over a window = `cum_kwh(t1) - cum_kwh(t0)` with
  `t0 = 00:00` first day, `t1 = 00:00` day after last day (plan Table 1).
- Outcome = **average daily energy use (kWh/day)** = window energy / number of
  days in the window (plan: "dividing aggregate energy use by the number of days").

### Choices where the plan was silent/ambiguous
1. **Endpoint inclusivity.** Plan says `t1 = 00:00 hrs on the day following the
   last day` and, for the fallback endpoint, `t1* = latest valid reading prior
   to 00:00`. I include the reading **at or before** `t1` (`<= stop`), so a unit
   with a valid reading exactly at `00:00` day-following is treated as complete
   (`T* = T`) rather than losing a 15-minute step. Effect on results is
   negligible (all `T*/T >= 0.998`).
2. **Invalid readings (`is_valid == 0`).** Treated exactly as missing, per the
   plan ("Excluded observations and missing data are treated the same way"). They
   are dropped from endpoint selection. Because only endpoints determine the
   cumulative difference, interior invalid readings do not remove energy; only
   missing endpoints trigger the `Y = Y* x (T/T*)` extrapolation.
3. **Extrapolation.** Applied whenever `T* < T` using `Y* x (T/T*)`, as the plan
   specifies. In practice endpoints are almost always present, so the adjustment
   is <0.2% for every unit.

## Exclusions

4. **75% data rule.** Units with `T*/T < 0.75` for the relevant outcome window are
   excluded (plan). No unit failed this in any window, so `n = 196` for all
   estimands.
5. **Non-personalized-letter exclusion.** The plan excludes units that received
   non-personalized letters (a consequence of missing baseline data). The raw
   file does not contain a letter-personalization field, and every unit has a
   complete baseline, so I kept all units and instead handled baseline
   missingness through imputation + an indicator (below). Documented as a
   limitation.

## Baseline covariate and missingness

6. **Baseline average daily energy use** computed over 2018-08-01..2018-08-14
   (14 days) using the same endpoint/extrapolation rule.
7. **Missing-baseline indicator.** The plan creates a per-baseline-day missing
   indicator and imputes missing days with the same-development/same-size mean.
   I flag a unit as imputed (=1) if any baseline day is fully missing or the
   baseline window is truncated; imputed values are replaced by the
   development x bedroom-block mean. **In this dataset every unit has complete
   baseline data**, so the indicator is constant (0) and is dropped by
   `statsmodels` (stated in `model_summary`). This is reported, not hidden.

## Model specification

8. **Primary model** exactly as the plan: OLS of average daily energy use on
   `treatment`, the baseline-energy covariate, and block fixed effects.
9. **Fixed effects.** Randomization blocks = `development x bedroom-size group`
   (plan's Table 2). I implemented this as a single categorical `block` =
   `development_bedroomgroup` factor. The plan's earlier parenthetical also
   mentions "by missing baseline energy use"; since that indicator is constant
   here, it cannot and does not change the fit.
   - Bedroom blocks: 1 = {EF, 02, 03}, 2 = {04}, 3 = {05}, 4 = {06, 07}.
   - `bedrooms` values in the file are `02,03,04,05,06,07,EF` (clean; the mixed
     dtype noted in the schema summary was a parser artifact).
10. **Variance estimator.** **HC2 heteroskedasticity-robust** standard errors,
    as the plan text explicitly states. (The advisory `analysis_spec.json` said
    `nonrobust`; the plan takes precedence, so I used HC2.)
11. **Inference.** Two-tailed tests, p-values reported as observed; no
    multiple-comparison adjustment (plan explicitly states none). Confidence
    intervals are the HC2 (normal-based) 95% Wald intervals from `statsmodels`.
    Several p-values **underflow to 0.0** in double precision given |t| > 40;
    this is a numerical artifact, not a claim of exactly-zero probability.

## Estimands reported

12. **Primary:** RQ1 one-week ITT and RQ2 eight-week ITT (plan's two primary
    tests, the parameter of interest is the treatment coefficient `beta_1`).
13. **Secondary (exploratory):** week-by-week ITT estimates for weeks 2-8 inside
    the eight-week window, matching the plan's "by week" secondary-outcome list
    and its attenuation-over-time exploratory aim. Week 1 equals the RQ1 window
    and is reported there rather than duplicated. These are exploratory and not
    used for confirmatory inference.
14. **Not reported.** The plan's secondary outcome "past the eight-week outcome
    period" is **not estimable**: the data end on 2018-10-16, exactly the last
    day of the eight-week window, so no post-eight-week follow-up exists.
15. **Sensitivity analyses** described in the plan (same-units sample for both
    windows; 1st/99th-percentile bounding imputation) are out of scope for this
    primary deliverable and are not included.

## Reproducibility

- Script: `output/generated_code.py` (reads only `input/raw_data/`, writes
  `output/results.json`).
- Environment: Python 3.14, pandas 3.1.0, statsmodels 0.15.0.
- Results: `output/results.json` (9 objects).
