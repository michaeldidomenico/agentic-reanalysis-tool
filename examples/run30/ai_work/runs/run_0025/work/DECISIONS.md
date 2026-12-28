# Methodological Decisions — Project 1808 (run_0025)

Independent execution of the analysis plan "Using social norms to decrease energy
use in public housing" (NYCHA). All choices below are either explicit plan
requirements (marked **[plan]**) or my own defensible decisions where the plan was
silent/vague (marked **[decision]**).

## Data & raw columns
- **File**: `input/raw_data/nycha_energy.csv` (1,448,832 rows). Real columns used:
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`. No column names were invented.
- `bedrooms` is a coded string (`EF`, `02`–`07`); it was read as `str` so that the
  leading-zero codes survive (otherwise `03` would parse to integer 3).
- The data are a complete apartment × 15-minute grid: 196 apartments × 7,392
  timestamps = 1,448,832 rows exactly. `development`, `bedrooms` and `treatment`
  are constant within `apartment_id` (verified).

## Unit of analysis
- **[plan]** Energy use is aggregated to the **unit** level for each observation
  period; the analysis sample is therefore 196 units (one row each).

## Derived outcomes (the plan's transformations)
- **[plan]** Energy over a period = `cumulative_kwh(t1) − cumulative_kwh(t0)`,
  because `cumulative_kwh` is a monotone odometer reading (verified: 0 negative
  first-differences among valid readings).
- **[plan]** Average daily energy use = period total ÷ number of days in the period.
- **Period endpoints** (plan Table 1):
  - baseline: 2018-08-01 00:00 → 2018-08-15 00:00 (14 days)
  - one-week: 2018-08-22 00:00 → 2018-08-29 00:00 (7 days)
  - eight-week: 2018-08-22 00:00 → 2018-10-17 00:00 (56 days)
- **[decision] Missing-endpoint extrapolation.** If the exact endpoint reading is
  unavailable, use the first valid reading at/after `t0` (`t0*`) and the last
  valid reading at/before `t1` (`t1*`), then extrapolate
  `Y = Y* × (T / T*)` where `T* = t1* − t0*` and `T` is the nominal period length.
  This follows the plan's stated rule. `T*/T` (coverage) is retained per unit/period.
  In practice coverage exceeded 99% everywhere, so extrapolation had a negligible
  effect (max scaling ≈ 1.001).

## Exclusions
- **[plan/spec]** Records with `is_valid == 0` (malfunctioning sensors) are excluded
  and treated as missing **before** endpoint selection (50,686 rows, 3.5%).
- **[plan]** Analytic sample excludes units with **< 75%** coverage of the outcome
  period. **No unit was excluded**: every unit had > 99% coverage in every period
  (min baseline 0.9993, week1 0.9985, week8 0.9994).
- **[decision]** I did not apply any additional outlier trimming based on the
  outcome distribution. The plan says only that the distribution would be examined
  blind to treatment to set criteria; the data carry an explicit `is_valid`
  malfunction flag which I used as the exclusion criterion, and per-unit daily use
  showed a plausible range (≈8–34 kWh/day) with no extreme values.

## Bedroom blocking
- **[plan]** Bedroom groups (Table 2), from the coded field:
  - Block 1 = `EF`, `02`, `03` (efficiency / studio / 1 bedroom)
  - Block 2 = `04` (2 bedroom)
  - Block 3 = `05` (3 bedroom)
  - Block 4 = `06`, `07` (4 / 5 bedroom)

## Baseline covariate & missing-baseline indicator
- **[plan]** `Z` = baseline average daily energy use **and** an indicator for imputed
  baseline energy.
- **[decision]** A unit is flagged `baseline_missing = 1` if its baseline coverage
  falls below the 75% threshold; imputation (if needed) would use the mean of
  same-`development` × same-bedroom-block units with valid data, falling back to
  the development mean. **No unit required imputation** (all baseline coverage
  > 99.9%), so `baseline_missing` is identically 0 and the indicator term is
  dropped from the formula to avoid a constant column. The baseline average daily
  use is included as a continuous precision covariate, as the plan requires.

## Statistical model
- **[plan]** OLS with `Y ~ treatment + baseline_energy + missing_indicator + block FE`,
  estimated with `statsmodels.formula.api.smf.ols`.
- **[plan]** **HC2** heteroskedasticity-robust standard errors (`cov_type="HC2"`).
  (The advisory `analysis_spec.json` lists `vcov_type="nonrobust"` in its metadata,
  but its own notes and the plan text both require HC2; I followed the plan.)
- **[plan]** Block fixed effects = **development × bedroom-size group × missing
  baseline**. Implemented as a single categorical `C(block)`. Because no unit has a
  missing baseline, this reduces to `development × bedroom_block` (28 cells).
- **[decision]** The `treatment` column is the random-assignment indicator; the
  estimand is the ITT coefficient `β1` on `treatment` (**[plan]**).
- **[decision]** No adjustment for multiple comparisons (**[plan]** explicitly says
  none), two-tailed tests.

## Estimands produced
1. **Primary — one-week** (Aug 22–28): average daily energy use, kWh/day.
2. **Primary — eight-week** (Aug 22–Oct 16): average daily energy use, kWh/day.
3. **Secondary — first day** (Aug 22), a shorter time period per the plan's
   secondary-outcome description.
4. **Secondary — final week of the eight weeks** (Oct 10–16), used to examine
   attenuation over time (an exploratory aim named in the plan).

- **[decision] "Past the eight-week outcome period" was not estimated.** The raw
  data end at 2018-10-16 23:45, i.e. exactly at the end of the eight-week window,
  so no post-period data exist. Rather than fabricate a window, I substituted the
  final-week attenuation estimand and document the omission here.

## Results (HC2 robust)
| Outcome | Estimate (kWh/day) | SE | 95% CI | n |
|---|---|---|---|---|
| One-week | −4.241 | 0.102 | [−4.440, −4.041] | 196 |
| Eight-week | −4.110 | 0.097 | [−4.300, −3.921] | 196 |
| First day | −4.154 | 0.142 | [−4.433, −3.875] | 196 |
| Final week | −4.069 | 0.103 | [−4.270, −3.867] | 196 |

All effects are large and negative (≈ −4 kWh/day, ≈ −19–20% of the ≈21.0 kWh/day
baseline mean) with p-values below numerical precision (reported as 0.0 where the
double-precision tail underflows; the first-day p printed as 5.8e-187). Baseline
was balanced across arms (raw baseline difference ≈ −0.7 kWh/day).

## Environment
- Python analysis with pandas + statsmodels; script is `output/generated_code.py`
  and is run from the run directory so it reads `input/raw_data/nycha_energy.csv`
  and writes `output/results.json`.
