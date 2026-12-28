# Methodological Decisions — Run 0008

Project 1808: *Using social norms to decrease energy use in public housing*
(NYCHA energy-feedback letters). Independent analyst run.

The analysis plan (`plan_text.md`) is the source of truth. Everything below is a
choice I made where the plan was silent, ambiguous, or where the raw data
required a concrete implementation. The advisory `analysis_spec.json` was consulted
but the plan's explicit language governs.

## Data

- **File:** `input/raw_data/nycha_energy.csv` (1,448,832 rows; 196 apartments;
  7 developments; 7 bedroom codes; 90 treated / 106 control units).
- **Structure:** 15-minute cumulative-kWh WEM readings, 7,392 rows per apartment,
  spanning 2018-08-01 00:00 through 2018-10-16 23:45 (77 full days). Confirmed
  the odometer is monotone non-decreasing within apartment, so period energy =
  difference of cumulative readings.
- **Sensor validity:** `is_valid == 0` rows have a **zero first difference**
  (the odometer does not advance), i.e. a missing/excluded reading. These occur
  as isolated 15-minute intervals (max run length = 4, i.e. 1 hour); there are no
  fully-missing days. Plan rule "excluded observations and missing data are
  treated the same way" is implemented by dropping `is_valid == 0` readings.

## Derived variables

- **Bedroom blocks** (plan Table 2): `EF`,`02`,`03` → block 1; `04` → 2;
  `05` → 3; `06`,`07` → 4.
- **Energy over a period** (plan "Transformations of Variables"): for each unit
  and period, `t0* = first valid reading at/after period start`,
  `t1* = last valid reading strictly before period end`,
  `Y* = cumulative(t1*) − cumulative(t0*)`, `T* = t1* − t0*`,
  and `Y = Y* × (T / T*)` where `T = t1 − t0`. This is the plan's
  missing-endpoint extrapolation; it also removes the zero increments of invalid
  readings. Note the data terminate at 2018-10-16 23:45, so the eight-week
  period end (2018-10-17 00:00) has no reading and `t1*` = 2018-10-16 23:45 for
  every unit.
- **Average daily energy use** = period total kWh / number of days in the period
  (baseline 14; one-week 7; eight-week 56; weeks 1–4 and 5–8 = 28).
- **Baseline covariate** = average daily energy use over 2018-08-01 → 2018-08-14.
  Named `baseline_energy_use` to match the advisory spec's covariate label.
- **Missing-baseline indicator** = 1 if a unit has **any** baseline day with no
  valid reading. **Result: no unit has a fully-missing baseline day**, so the
  indicator is constant 0. The plan's mean-imputation (same size / same building)
  therefore never triggers; the code path is retained for fidelity.

## Observation periods

| Period      | Start            | End (exclusive)   | Days |
|-------------|------------------|-------------------|------|
| baseline    | 2018-08-01 00:00 | 2018-08-15 00:00  | 14   |
| one-week    | 2018-08-22 00:00 | 2018-08-29 00:00  | 7    |
| eight-week  | 2018-08-22 00:00 | 2018-10-17 00:00  | 56   |
| weeks 1–4   | 2018-08-22 00:00 | 2018-09-19 00:00  | 28   |
| weeks 5–8   | 2018-09-19 00:00 | 2018-10-17 00:00  | 28   |

## Analytic-sample exclusions

- **75% coverage rule** (plan): keep units with `T* ≥ 0.75 × T`. Every unit
  satisfies this in both primary periods → **n = 196 for all analyses**.
- **Non-personalized-letter exclusions** (plan): units with missing baseline
  data would be excluded from the one-week analysis and units with >2 such
  periods from the eight-week analysis. Because no unit has missing baseline
  data, no unit is excluded.
- **Treatment integrity:** `treatment` has both levels (0/1) in every retained
  sample; all remaining block cells contain both with at least one unit.

## Statistical model

- OLS via `statsmodels` (`smf.ols`):
  `Y_daily ~ treatment + baseline_energy_use + C(block)`,
  where `block = development × bedroom_block × baseline_imputed_indicator`
  (28 levels; the missing-baseline factor is inert here because it is constant).
  This implements the plan's `α_b` block fixed effects (randomization blocks are
  development × bedroom group).
- **`baseline_imputed_indicator` handling:** it is exactly collinear with the
  intercept (constant 0). To avoid a rank-deficient design I include it in the
  model only if it varies; here it does not, so it is absorbed by the intercept.
  I verified this leaves the treatment estimate unchanged.
- **Variance estimator:** **HC2 heteroskedasticity-robust SE** — the plan
  explicitly requires HC2 (the advisory spec's `nonrobust` default was not
  followed, per the TASK's instruction that the plan governs).
- **Parameter of interest:** the `treatment` coefficient = ITT effect, in kWh
  per day.
- **p-values:** computed as `2 · t.sf(|t|, df_resid)`; the default statsmodels
  p-value underflows to exactly 0.0 for these very large t-statistics, so the
  scipy survival function was used to report the true values.

## Results (ITT, kWh/day)

| Outcome                         | β₁     | SE     | 95% CI            | p       | n   |
|---------------------------------|--------|--------|-------------------|---------|-----|
| One-week (Aug 22–28)            | −4.245 | 0.102  | [−4.444, −4.045]  | 7.7e−90 | 196 |
| Eight-week (Aug 22–Oct 16)      | −4.113 | 0.097  | [−4.302, −3.923]  | 4.3e−91 | 196 |
| Weeks 1–4 (secondary)           | −4.147 | 0.100  | [−4.344, −3.951]  | 2.6e−89 | 196 |
| Weeks 5–8 (secondary)           | −4.078 | 0.096  | [−4.267, −3.889]  | 7.9e−91 | 196 |

## Secondary/exploratory scope

- The plan lists exploratory/secondary outcomes vaguely ("e.g., day,
  morning/afternoon, by week") and a period "past the eight week outcome period".
- I report two secondary estimands — weeks 1–4 and weeks 5–8 — as a "by week /
  attenuation" analysis under the same model.
- The "past the eight-week period" estimand is **not estimable**: the raw data
  end on 2018-10-16 23:45, the last instant of the eight-week window. This is
  documented rather than fabricated.

## Robustness checks (not reported as primary)

- Raw difference in means (one-week): −4.88 kWh/day; (eight-week): −4.75.
- Additive FE (`development` + `bedroom_block`): β₁ = −4.243 / −4.121.
- No block FE (`treatment + baseline_energy_use`): β₁ = −4.246 / −4.123.
- Alternative outcome definition summing valid 15-min deltas and scaling to the
  full period (`Σ delta × N_intervals / N_valid`): β₁ = −4.338 / −4.290.
  All specifications agree within ~0.2 kWh/day, so conclusions are not sensitive
  to the FE parameterization or the precise missing-data extrapolation.
