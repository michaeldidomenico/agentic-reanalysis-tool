# Methodological Decisions — Run 0007

Project 1808: *Using social norms to decrease energy use in public housing* (NYCHA).
Data: `input/raw_data/nycha_energy.csv` — 1,448,832 rows, 196 apartments, 7
developments, 15-minute cumulative-kWh readings, 2018-08-01 00:00 to 2018-10-16 23:45.

Everything below is a choice the plan left ambiguous, silent, or that had to be
resolved to make the plan executable. Choices dictated explicitly by the plan are
implemented verbatim and are not listed as "decisions".

## Data and columns
- Real columns used: `apartment_id`, `development`, `bedrooms`, `treatment`,
  `reading_datetime`, `cumulative_kwh`, `is_valid`. No invented columns.
- `bedrooms` is read as a string to preserve codes `EF, 02, 03, 04, 05, 06, 07`
  (pandas otherwise coerces to mixed int/str). Verified value set matches the plan.
- `treatment` is constant within `apartment_id` (0: 106 units, 1: 90 units). It is
  a unit-level random-assignment indicator, as the plan describes.

## Energy-use derivation (primary design decision)
- The plan defines period energy as `Y = kwh(t1) - kwh(t0)` on cumulative odometer
  readings. I compute it at the **unit** level by differencing the two endpoint
  readings of each observation period.
- **Endpoints (missing-endpoint rule).** `t*0 = first valid reading at/after the
  period start`; `t*1 = last valid reading at/before the period stop`. I treat the
  stop boundary as **inclusive** (`<= t1`) because the reading timestamped at the
  stop represents cumulative use up to that instant (e.g. `kwh(Aug 29 00:00) −
  kwh(Aug 22 00:00)` is exactly the 7-day total). The plan's wording "latest valid
  reading *prior to* 00:00" is applied literally only when no valid reading exists
  at the boundary — which is exactly the eight-week case (data end 2018-10-16
  23:45; no reading at 2018-10-17 00:00).
- **Span scaling.** `Y = Y* × (T / T*)` with `T* = t*1 − t*0`, exactly as the plan
  specifies. For the eight-week period this inflates by 80640/80625 (a 0.019%
  correction). For baseline and one-week periods `T* = T` for essentially all units.
- **Interior gaps.** Because invalid rows repeat the previous odometer value and
  endpoints are chosen among *valid* readings only, interior invalid readings do
  not affect the endpoint difference. No interior imputation is needed.
- **Average daily use** = period total ÷ number of days in the period (14 baseline,
  7 one-week, 56 eight-week, 1 first-day, 49 weeks-2-to-8), per the plan.

## Sensor exclusions
- The plan says to exclude malfunctioning-sensor records and treat excluded data
  like missing data. I drop all rows with `is_valid == 0` **before** selecting
  endpoints. This is the only exclusion operating at the reading level.
- The plan's "examine the distribution blind to treatment to set criteria" cannot
  be executed post hoc without inducing researcher degrees of freedom; I use the
  provided `is_valid` flag as the sole malfunction criterion. Documented as a choice.

## Analytic-sample rule (75% coverage)
- The plan states `T* ≥ 0.75 × T`. I implement the explicit inequality (include if
  coverage ≥ 75%), which is the operative formula even though the surrounding prose
  says "more than 75 percent missing". Applied per outcome period, so the one-week
  and eight-week samples may differ (they do not here).
- Result: every unit has coverage ≥ 99.8% in every period; **no unit is excluded**
  by this rule. All 196 units enter every model.

## Baseline covariate and missing-baseline indicator
- Baseline average daily energy use over 2018-08-01 to 2018-08-15 is computed with
  the same endpoint/span-scaling rule and used as `baseline_energy_use`.
- The plan's day-level imputation ("mean use of same-size units in the same
  building") is **not triggered**: every unit has valid baseline coverage
  (≥ 99.9% of the period). Therefore `baseline_imputed_indicator = 0` for all units.
- Because the indicator is constant, it is perfectly collinear with the intercept
  and is **not entered as a separate regressor**. It is instead absorbed through the
  block fixed effects (see below), exactly as the plan's block definition intends.

## Block fixed effects
- The plan defines blocks as **development × bedroom-size group × missing-baseline
  indicator**. I follow this literally: `block = development × bedroom_block ×
  baseline_imputed_indicator`. Bedroom groups follow Table 2:
  1 = {EF, 02, 03}, 2 = {04}, 3 = {05}, 4 = {06, 07}.
- Since the missing indicator is 0 everywhere, the effective blocking is
  development × bedroom group (7 × 4 = up to 28 cells; 28 non-empty cells here).
- The advisory `analysis_spec.json` listed block FE as `development` and
  `bedroom_block` separately; the plan's explicit definition is used instead.

## Model, estimand, and inference
- Primary model fitted with `statsmodels.formula.api.ols`:
  `Y ~ treatment + baseline_energy_use + C(block)`, fitted with `cov_type="HC2"`
  (heteroskedasticity-robust) as the plan explicitly requires.
- Estimand: the ITT effect `β1` — the coefficient on `treatment` — reported in
  kWh/day. Negative = reduction in average daily energy use.
- Two-tailed tests. p-values are recomputed with `scipy.stats.t.sf` on the HC2
  t-statistic because statsmodels underflows the printed p to 0.0 for these
  very large t-statistics.
- No multiple-comparison adjustment (plan states none, two primary tests).

## Reported estimands
- **Primary (plan research questions 1 and 2):** one-week (2018-08-22 to 08-29) and
  eight-week (2018-08-22 to 10-17) ITT effects on average daily energy use.
- **Secondary (plan's "shorter/later time periods"):** first day (2018-08-22) and
  weeks 2–8 (2018-08-29 to 10-17), fitted with the same primary model. These map to
  the plan's secondary-outcome language ("day", "by week").
- **Not reported:** the plan's secondary outcome "past the eight-week period"
  cannot be estimated — the raw data end 2018-10-16, so no post-eight-week window
  exists. Reported as infeasible rather than fabricated.
- The plan's exclusion of units sent non-personalized letters is **not applicable**:
  the dataset contains no letter-personalization / mailing-count field.

## Environment
- Python 3, statsmodels 0.15.0, pandas 3.1.0, numpy 2.5.4, scipy available.
- Final script: `output/generated_code.py` (self-contained, reads raw CSV, writes
  `output/results.json`). Re-running reproduces the results exactly.
