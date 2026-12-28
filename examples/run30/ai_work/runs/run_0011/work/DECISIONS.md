# Methodological Decisions -- Project 1808 (run_0011)

Every choice below was made where the analysis plan is silent, ambiguous, or where the
advisory `analysis_spec.json` conflicts with the plan. Explicit plan requirements (periods,
endpoint rule, HC2 SEs, block fixed effects, 75% coverage rule, covariate set) were followed.

## 1. Data source and column verification
- Plan says use 15-minute interval WEM data if available; it is available, so the day-level
  fallback was not used.
- Single raw file: `input/raw_data/nycha_energy.csv` (1,448,832 rows).
- Verified real columns against `work/compact_schema.json`: `apartment_id`, `development`,
  `bedrooms`, `treatment`, `reading_datetime`, `cumulative_kwh`, `is_valid`.
- **`bedrooms` dtype:** schema reports `int64`, but the raw CSV actually stores coded strings
  (`'EF','02','03','04','05','06','07'`). It was read with `dtype={'bedrooms': str}` and mapped
  to the plan's Table 2 blocks. Reading it as the default mixed type raises errors.
- **The advisory spec's `outcome_column: cumulative_kwh` and empty `treatment_column` are
  rejected.** `cumulative_kwh` is a raw odometer reading, not an outcome; outcomes are derived
  (plan: "outcome variables ... will be calculated from the raw 15-minute interval WEM
  readings"). The treatment column is `treatment`. The spec's `vcov_type: "nonrobust"` is also
  rejected: the plan explicitly requires HC2 robust SEs.

## 2. Units of analysis
- 196 units (`apartment_id`), each with a complete 7,392-interval grid (Aug 1 00:00 – Oct 16
  23:45, 2018). No rows are absent; missingness appears only as `is_valid == 0` flags
  (50,686 readings, ~3.5%).
- `development`, `bedrooms`, `treatment` are constant within unit (verified). Unit-level
  aggregation is therefore well defined.

## 3. Energy-use derivation (plan endpoint rule)
For each unit and period:
- Masks `is_valid == 0` readings (plan: "excluded observations and missing data are treated the
  same way").
- `t0*` = **first valid reading at/after** the period start. (Plan text says "following"; I use
  `>=` so a valid reading exactly at 00:00 is kept. A strictly-after rule would needlessly
  discard valid midnight endpoints.)
- `t1*` = **last valid reading at/before** the period end boundary. For the eight-week period
  the boundary (Oct 17 00:00) does not exist in the data (max Oct 16 23:45), so the latest valid
  reading ≤ boundary is used, exactly as the plan prescribes for missing endpoints.
- `T* = (t1* - t0*)` minutes; `T` = full period minutes; `Y = Y* × (T/T*)`; average daily use =
  `Y / days`.
- Cumulative odometer readings are monotone non-decreasing within every unit (0 negative
  differences), so the difference-in-readings estimator is well behaved and gaps between valid
  readings are correctly spanned.
- **Periods used** (plan Table 1): baseline Aug 1–14 (14 d); one-week Aug 22–28 (7 d);
  eight-week Aug 22 – Oct 16 (56 d). Secondary: week 2 (Aug 29–Sep 4) and weeks 2–8 (Aug 29 –
  Oct 16).

## 4. Missing-data handling
- The plan's per-day mean imputation (same size, same building) was **not** required: because
  the WEM readings are cumulative and monotone, a unit's period total is recovered exactly by
  spanning missing intervals between the surrounding valid readings. No unit had an entirely
  missing day.
- The plan's extrapolation `Y = Y* × (T/T*)` was applied to all units (trivially for units with
  full endpoint coverage).
- **Baseline-missing indicator** (the plan's Z term): coded 1 if the unit's baseline endpoints
  were missing, i.e. baseline coverage `T*/T < 1` (3 units), else 0. Rationale: the plan ties
  imputation to the extrapolation formula, so "needed imputation" = "endpoints missing". A
  broader definition ("any invalid baseline reading") would flag all 196 units and be collinear;
  that reading is recorded here but not used. This yields estimable variation (193 / 3).

## 5. Exclusions applied before fitting
- Invalid sensor readings: masked (see §3).
- **75% coverage rule** (plan): include a unit only if `T*/T ≥ 0.75` for the specific outcome
  period. In this data all units pass for every period (minimum coverage 0.9985; the eight-week
  value is 0.9998 for all units because the last available reading is 23:45 rather than 00:00).
  **No observations were dropped for the 75% rule.** Analytic n = 196 for all estimands.
- Plan's exclusion of units sent non-personalized letters (or controls missing >2 periods)
  could not be applied -- no mailing/personalization variable exists in the data. Documented as
  a non-applicable rule.
- Verified both treatment levels (0 and 1) remain after every filter.

## 6. Statistical model
Plan model: `Y_i = β0 + β1·T_i + π'Z_i + α_b + ε_i`.
- **Z (covariates):** baseline average daily energy use + baseline-missing indicator.
- **α_b (block fixed effects):** development × bedroom-size group (plan Table 2 blocks:
  {EF,02,03}→1, {04}→2, {05}→3, {06,07}→4). Realized as `C(block)` with
  `block = development_bedroomblock` (50 non-empty cells).
- **Collinearity resolution:** the plan parenthetically defines the block as "development by
  bedroom size group **by missing baseline energy use**" while *also* listing the missing
  indicator in Z. Including the indicator in both places makes the design exactly
  rank-deficient (the binary indicator is a linear combination of the block dummies).
  I keep the block at the *randomization* grain (development × bedroom block) and carry the
  missing indicator once, as the Z covariate. This is a well-posed, non-singular design. As a
  robustness check, the three-way `C(development*bedroom_block*baseline_imputed)` specification
  (without the duplicate covariate) gives nearly identical estimates (one-week −4.239 vs
  −4.234; eight-week −4.087 vs −4.105), so the choice does not drive conclusions.
- **Covariate centering not applied** -- unnecessary for the treatment coefficient.
- **SE type:** HC2 heteroskedasticity-robust (explicit plan requirement). No clustering:
  randomization/assignment is at the unit level and the plan specifies HC2.
- **Estimation:** `statsmodels` OLS (`smf.ols`).
- **Inference:** two-tailed; thresholds 1%, 5%, 10%; no multiple-comparison adjustment (plan).
- **p-values:** statsmodels underflows these extremely large |t| statistics to 0.0, so precise
  two-tailed p-values were recomputed from the model t-statistic and residual df via
  `scipy.stats.t.sf`. Reported p-values are ~1e-89 (still far below all thresholds).

## 7. Secondary / exploratory estimands
- The plan lists secondary outcomes as shorter periods and explicitly anticipates checking
  attenuation over time. I report two: **week 2** (a single shorter week) and **weeks 2–8**
  (persistence beyond the first week), using the same model and derivation.
- The spec's fourth estimand ("energy use past the eight-week period") is **not estimable**:
  the data end at Oct 16, 2018, exactly at the eight-week boundary; no post-eight-week readings
  exist. Omitted and documented.

## 8. Headline results
| Estimand | Estimate (kWh/day) | SE (HC2) | p | n |
|---|---|---|---|---|
| One-week ITT (primary) | −4.2335 | 0.1015 | 1.4e-89 | 196 |
| Eight-week ITT (primary) | −4.1047 | 0.0967 | 1.1e-90 | 196 |
| Week-2 (secondary) | −4.0693 | 0.1073 | 2.2e-83 | 196 |
| Weeks 2–8 (secondary) | −4.0862 | 0.0979 | 1.3e-89 | 196 |

All estimates are negative (treated units use less energy), highly significant, and well above
the plan's ~2.5% "cost-effective" benchmark relative to control means (~20 kWh/day).
