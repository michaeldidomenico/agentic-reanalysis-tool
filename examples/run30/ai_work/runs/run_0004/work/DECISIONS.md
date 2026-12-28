# Methodological Decisions — run_0004

Independent reanalysis of OES project 1808 ("Using social norms to decrease energy
use in public housing"). The analysis plan (`plan_text.md`) is the authority;
everything it states explicitly is followed exactly. Every choice it leaves
ambiguous is recorded below. The advisory `work/analysis_spec.json` was consulted
but is not binding.

## Data & schema
- Single raw file: `input/raw_data/nycha_energy.csv` (1,448,832 rows).
- Real columns used: `apartment_id`, `development`, `bedrooms`, `treatment`,
  `reading_datetime`, `cumulative_kwh`, `is_valid`. No invented columns.
- `bedrooms` is read as a string (`EF`, `02`–`07`); the plan's codes are strings.
- 196 units (apartments) across 7 developments (28 units each); 90 treated,
  106 control. `treatment` is constant within unit. 77 days of 15-minute
  readings (Aug 1 00:00 – Oct 16 23:45).

## Explicit plan requirements followed
- Outcome periods: baseline Aug 1–14 (T = 14 d), one week Aug 22–28 (T = 7 d),
  eight weeks Aug 22–Oct 16 (T = 56 d), each `[00:00 first day, 00:00 day after
  last day)`.
- Energy use computed from cumulative kWh readings as a difference of endpoints.
- Bedroom blocks (Table 2): block 1 = `EF`,`02`,`03`; block 2 = `04`;
  block 3 = `05`; block 4 = `06`,`07`.
- Baseline-period coverage excludes units with missing/excluded data; analytic
  sample uses the period-specific coverage rule.
- Primary model: `Y ~ treatment + baseline energy use + missing-baseline indicator
  + block fixed effects`, HC2 heteroskedasticity-robust SEs, two-tailed tests.
- No multiple-comparison adjustment (plan states none is needed).

## Decisions the plan left ambiguous

1. **Sensor exclusion flag.** The plan says to exclude malfunctioning-sensor
   records but does not name a rule. The data ships an `is_valid` flag, so all
   records with `is_valid == 0` (50,686 of 1,448,832 readings, ~3.5%) are treated
   as excluded/missing. This matches the advisory spec's exclusion rule.

2. **Endpoint selection & extrapolation.** Cumulative readings are strictly
   monotonic (no resets), so period energy = difference of bracketing readings.
   For each period and unit: `t0*` = first valid reading at/after the period
   start, `t1*` = last valid reading at/before the period end. `Y* = cum(t1*) −
   cum(t0*)`, `T* = t1* − t0*`, and `Y = Y* × (T/T*)` per the plan. For the
   eight-week period the data end at Oct 16 23:45, so `t1*` is 15 min short of
   the nominal end and the extrapolation factor is ~1.0002.

3. **Analytic-sample (coverage) rule.** The plan's formula (`T* ≥ 0.75·T`,
   e.g. ≥ 7,560 min for the one-week period) is applied. Because invalid readings
   are isolated single 15-minute points (max contiguous invalid run = 4), `T*/T`
   ≥ 0.9985 for every unit in every period. **No unit was excluded**; both
   primary estimands use all 196 units. (The prose "missing more than 75% of the
   period" appears to be a typo; the explicit formula and worked one-week example
   — 0.75·T — were followed.)

4. **Baseline covariate construction.** The plan specifies day-level imputation
   for missing baseline days. Implemented as: for each of the 14 baseline days,
   a unit-day is *missing* if either 00:00 boundary reading (`day`, `day+1`) is
   absent or invalid; otherwise daily use = `cum(day+1)−cum(day)`. Each missing
   unit-day is imputed with the mean of units of the same
   `development × bedroom_block` (fallback: development mean, then the overall
   day mean). `baseline_energy_use` = mean of the 14 daily values.
   `baseline_imputed_indicator` = 1 if any of the 14 days was imputed (24 units),
   else 0. This is faithful to the plan's "mean of same size in same building"
   rule; using `bedroom_block` as the size proxy follows the plan's own blocking
   definition. (Alternative simple endpoint-difference baseline changes the
   treatment estimates by < 0.02 kWh/day.)

5. **Block fixed effects.** The plan's model states blocks are
   "development by bedroom size group by missing baseline energy use", but it
   also states randomization occurred within "development by bedroom size group".
   The missing indicator is *nested* inside that three-way block and is already
   included in the model as a covariate, so using the three-way block would
   create exact collinearity. I use the randomization block
   `C(development) * C(bedroom_block)` (28 cells; one small cell is control-only
   but the treatment effect remains identified from the other cells) and keep
   `baseline_imputed_indicator` as a covariate. This is also consistent with the
   advisory spec's fixed effects (`development`, `bedroom_block`). Sensitivity
   fits with the three-way block, additive FE, or no block FE give estimates
   within 0.06 kWh/day of the reported values.

6. **Inference distribution.** HC2 robust SEs are plan-explicit. The plan does
   not state the reference distribution. Because N = 196 is small and the t
   statistics are extreme (t ≈ −39), a normal approximation makes the p-value
   underflow to exactly 0. I report two-sided p-values and 95% CIs from the
   **t distribution with model residual df = 165** (Stata-style small-sample
   inference). Either way, p < 0.001; the choice only affects reported precision,
   not conclusions.

7. **Estimands reported.** The plan fully specifies two confirmatory estimands
   (the one-week and eight-week ITT effects) with a single primary model, so
   `results.json` reports exactly those two. The plan's *secondary* outcomes
   ("shorter time periods (e.g., day, morning/afternoon, by week) and past the
   eight week outcome period") are explicitly exploratory and specify no model,
   time windows, or tests; moreover the data end at Oct 16 (the end of the
   eight-week window), so the "past eight weeks" outcome cannot be estimated.
   Those exploratory analyses are therefore not reported as confirmatory
   estimands.

8. **Units / orientation.** Estimates are in kWh per day; a negative value means
   the letter group used less energy (a reduction). ``confidence_interval`` is a
   two-element [lower, upper] array.

## Result summary (all 196 units)
| Outcome | Estimate (kWh/day) | SE (HC2) | 95% CI (t) | p |
|---|---|---|---|---|
| One week (Aug 22–28)  | −4.225 | 0.108 | [−4.438, −4.013] | 1.2e−85 |
| Eight weeks (Aug 22–Oct 16) | −4.099 | 0.103 | [−4.303, −3.896] | 1.9e−86 |

Both effects correspond to roughly a 20% reduction in average daily energy use and
comfortably exceed the plan's ~2.5% cost-effectiveness threshold.

## Robustness checks performed
- Block FE variants (three-way, additive, none): estimates range −4.20 to −4.24
  (week) and −4.06 to −4.12 (eight weeks).
- Baseline via day-level imputation vs. simple endpoint difference: < 0.02 kWh/day.
- Unadjusted difference in means: −4.88 (week), −4.75 (eight weeks); adding the
  baseline covariate and block FE yields the reported −4.23 / −4.10.
