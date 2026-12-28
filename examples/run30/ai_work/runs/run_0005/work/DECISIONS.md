# Methodological Decisions — run_0005

Project: *Using social norms to decrease energy use in public housing* (code 1808).
This file records every choice made where the analysis plan is silent, ambiguous,
or where the plan was adapted to the data actually supplied.

## 1. Data and column verification
- Single raw file: `input/raw_data/nycha_energy.csv` (1,448,832 rows).
- Verified columns (exact names): `apartment_id`, `development`, `bedrooms`,
  `treatment`, `reading_datetime`, `cumulative_kwh`, `is_valid`.
- 196 unique `apartment_id`; 7 `development` values (1–7); `bedrooms` ∈
  {EF, 02, 03, 04, 05, 06, 07} (read as strings to preserve leading zeros);
  `treatment` ∈ {0, 1} (106 control / 90 treated units, constant within unit).
- Data span: 2018-08-01 00:00 to 2018-10-16 23:45, a complete 15-minute grid
  (7,392 readings per unit).
- 50,686 readings flagged `is_valid == 0` (~3.5%, scattered 15-minute blips;
  the largest gap between consecutive valid readings for any unit is 75 minutes).

## 2. Outcome derivation (plan is explicit; implementation choices noted)
- Energy use over `[t0, t1)` = `cumulative_kwh(t1) − cumulative_kwh(t0)`; the
  series is monotonic (no negative increments), consistent with the odometer
  description.
- Endpoint selection: `t0*` = first **valid** reading at/after `t0`; `t1*` =
  last **valid** reading at/before `t1`. The plan specifies the exact endpoint
  reading when available and the nearest valid reading otherwise; using
  "first valid ≥ start" / "last valid ≤ end" reproduces the exact endpoint when
  the endpoint reading is valid and the fallback otherwise.
- Coverage `T*/T = (t1* − t0*)/(t1 − t0)`. When coverage < 1, energy is
  rescaled as `Y = Y* × (T/T*)` exactly as the plan prescribes.
- **Choice:** `t1*` uses "≤ end" (includes a reading exactly at the stop time,
  e.g. 00:00 Aug 15 / 00:00 Aug 29), rather than strictly "< end". This makes
  the all-valid case exact (`T*/T = 1`) and changes nothing materially (a
  15-minute difference at most).
- Average daily energy use = period energy ÷ number of days in the period
  (7 for one week and each study week; 56 for the eight-week period; 14 for
  baseline).

## 3. Invalid readings (`is_valid == 0`)
- Treated as missing, per the plan's "exclude energy use records due to
  malfunctioning sensors". Because the sensor records are cumulative, an
  invalid reading is skipped for endpoint selection; the endpoints themselves
  (first/last valid) are used for differencing.

## 4. Baseline covariate
- Baseline period = Aug 1 – Aug 14, 2018 (`t0` = 00:00 Aug 1, `t1` = 00:00
  Aug 15), i.e. 14 days, per Table 1.
- `baseline_energy_use` = (kWh(Aug 15 00:00) − kWh(Aug 1 00:00)) / 14 using the
  same endpoint method.

## 5. Baseline imputation and the missing-baseline indicator
- **Decision:** no baseline imputation was triggered. A unit-day is "missing" if
  it has no valid reading on any of the 14 baseline days; **zero** unit-days are
  missing (every unit has ≥ 1 valid reading on each baseline day, and endpoint
  coverage ≥ 99.9%).
- Consequently `baseline_imputed_indicator = 0` for all 196 units. It is a
  structural constant, absorbed by the model intercept, so it is dropped from
  the fitted formula (the name still appears in code). This is why results are
  reported on the full 196-unit sample.
- **Choice:** the plan's same-size/same-building imputation rule could not be
  exercised; the dataset has `development` but no separate "building" identifier,
  so if imputation had been needed it would have used `bedrooms` × `development`
  groups (the plan's stated fallback).

## 6. Treatment and block fixed effects
- Treatment column: `treatment`.
- **Choice:** `block` = `development` × bedroom-size-group (Table 2 mapping:
  EF/02/03 → 1; 04 → 2; 05 → 3; 06/07 → 4). The plan defines randomization
  blocks as "development by bedroom size group", so an interaction is used. The
  plan's parenthetical adds "…by missing baseline energy use", but that factor is
  constant zero (Section 5) and therefore cannot enter the interaction.
- All 28 development×block cells retain both treatment levels except `7_3`
  (a single control unit); the design remains estimable.

## 7. Estimator, standard errors, inference
- OLS via `statsmodels.formula.api.ols`; **HC2 heteroskedasticity-robust**
  standard errors, as the plan explicitly requires.
- Two-tailed tests; 95% confidence intervals from the HC2 covariance using the
  t distribution (`df = N − k`).
- No multiple-comparison adjustment (plan: only two primary tests, and the first
  week is embedded in the eight weeks).

## 8. Exclusion rules / analytic sample
- 75% coverage rule applied **per outcome period** (`T*/T ≥ 0.75`), as the plan
  specifies for the primary analysis. **Zero units were excluded** (minimum
  coverage 99.85%), so `n_analytic = 196` for every fitted model.
- The plan's additional exclusion of units receiving non-personalized letters
  (one-week) / more than two non-personalized letters (eight-week) could **not**
  be applied: the supplied data contain no letter-type / personalization field.
  All units were therefore retained.
- Treatment retains both levels (106 control / 90 treated) in every model.

## 9. Secondary outcomes
- The plan's secondary outcomes are "shorter time periods (e.g., day,
  morning/afternoon, by week)". **Choice:** report the **by-week** series as
  weeks 2–8 (week 1 is identical to the primary one-week outcome and is reported
  there), each with the same unit-level model, to characterize attenuation over
  time.
- The secondary outcome **past the eight-week period is not estimable**: the raw
  extract ends 2018-10-16 23:45, with no observations after the eight-week
  window. It is reported with null statistics and an explanatory note rather
  than omitted.

## 10. Environment
- Python 3.14, pandas, numpy, statsmodels. Lint: `ruff check --fix` (clean).

## 11. Headline results (kWh/day)
- One week: ITT = −4.241 (HC2 SE 0.102), 95% CI [−4.440, −4.041], p < 0.001,
  N = 196.
- Eight weeks: ITT = −4.110 (HC2 SE 0.097), 95% CI [−4.300, −3.921], p < 0.001,
  N = 196.
- NOTE: the effects observed are an order of magnitude larger than the plan's
  ~2.5% cost-effectiveness benchmark. Inspection of the raw daily series shows a
  treatment–control gap of ≈ −0.6 kWh/day during the baseline window that jumps
  to ≈ −4.7 kWh/day beginning 2018-08-15 and persisting through the outcome
  period. This is a property of the supplied data, not of the estimator; the
  plan was executed as specified.
