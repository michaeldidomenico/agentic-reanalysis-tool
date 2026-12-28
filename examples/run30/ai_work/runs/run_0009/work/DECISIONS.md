# Methodological Decisions -- Run 0009 (Project 1808)

The analysis plan (`plan_text.md`) is the source of truth. This file records every
choice made where the plan is silent, vague, or where I deviated from the advisory
`analysis_spec.json`.

## Data & columns
- Single raw file `input/raw_data/nycha_energy.csv`; columns used (verified against
  `compact_schema.json`): `apartment_id`, `development`, `bedrooms`, `treatment`,
  `reading_datetime`, `cumulative_kwh`, `is_valid`.
- `bedrooms` is a string with values `EF, 02, 03, 04, 05, 06, 07`. I mapped these to
  the plan's Table-2 blocks: `{EF,02,03}->1`, `{04}->2`, `{05}->3`, `{06,07}->4`.
- `treatment` is constant within `apartment_id` (106 control / 90 treated units).
  Verified both arms are present in every model.

## Outcome construction (average daily energy use)
- The WEMs are cumulative odometers; energy = difference of cumulative readings.
- Periods taken verbatim from plan Table 1 (stop = 00:00 of the day *after* the last
  day): baseline = [Aug 1 00:00, Aug 15 00:00]; one-week = [Aug 22 00:00, Aug 29 00:00];
  eight-week = [Aug 22 00:00, Oct 17 00:00]. The data end at Oct 16 23:45, so the
  eight-week stop uses the last valid reading instead.
- **Endpoints:** the plan's fallback (`t0*` = first valid reading at/after the start;
  `t1*` = last valid reading at/before the stop) is applied to *all* units for a
  consistent estimator. This equals the exact boundary readings whenever they are
  valid, and otherwise the nearest valid readings.
- **Extrapolation:** `Y = Y* x (T/T*)` and average daily = `Y/T = Y*/T*`, where
  `Y* = cum(t1*) - cum(t0*)` and `T*` is the observed span in days. In this dataset
  `T*` is essentially the full period for every unit, so the scaling adjustment is
  negligible (<= ~0.1%).
- **Invalid readings:** records with `is_valid == 0` are excluded (plan "Data
  Exclusion"). They are treated as missing and handled by the endpoint rule above.
  Invalid readings carry a held (flat) cumulative value, so excluding them and using
  valid endpoints recovers the true odometer difference.

## Missing-data handling & analytic sample
- The plan excludes units missing > 75% of the outcome period, formalised as
  `T* >= 0.75 * T`. All 196 units satisfy this for both primary periods (max invalid
  share ~4.6% for one week, ~5.0% for eight weeks), so **n_analytic = 196** for each
  estimand. I additionally verified the invalid-reading share is far below 75% under
  the alternative "fraction of intervals" reading, so the sample is unchanged either way.
- No unit-level baseline imputation was required: no unit (and no calendar day) is
  wholly missing baseline data. Consequently the **baseline-missing indicator is
  constant (0 for all units)** and, per the "drop constant columns" guard, is omitted
  from the fitted formula. It is still constructed explicitly in code.

## Model specification
- `avg_daily ~ treatment + baseline_avg_daily + C(block)` fitted with `smf.ols`.
- `baseline_avg_daily` = baseline average daily energy use (the plan's precision
  covariate), computed with the same endpoint/extrapolation rule as the outcomes.
- **Block fixed effects:** the plan names blocks as "development by bedroom size group
  by missing baseline energy use". Because the missing indicator is constant here, the
  block reduces to `development x bedroom_block` (28 levels). This also matches the
  stated randomisation strata ("development by bedroom size group").
- **Standard errors: HC2 robust** (`cov_type="HC2"`). The plan explicitly mandates HC2,
  so I overrode the advisory spec's `vcov_type: "nonrobust"`.
- Unweighted OLS (no block-size weighting); the plan does not request weighting.
- Inference: two-tailed, no multiple-comparison adjustment (plan), alpha at 1/5/10%.

## Estimands reported
1. **Primary RQ1** -- ITT on average daily energy use, Aug 22-28, 2018.
2. **Primary RQ2** -- ITT on average daily energy use, Aug 22-Oct 16, 2018.
3. **Secondary (exploratory)** -- by-week window: week 2 (Aug 29-Sep 4, 2018), same model.
- The plan's other secondary outcome, "energy use past the eight-week outcome period",
  is **not estimable**: the raw data end at Oct 16 23:45, i.e. exactly at the end of the
  eight-week window, so no post-period observations exist.

## Other notes
- Effects are large (~ -4 kWh/day, ~ -20% of the control mean) and highly significant;
  this reflects the data as given (raw arm difference is ~ -4.7 to -4.9 kWh/day before
  baseline adjustment) and is not an artefact of the specification.
- Reported p-values underflow to `0.0` in double precision (|t| ~ 40); the tests are
  decisive rather than literally zero-probability.
- Environment: Python 3 / pandas / statsmodels; script is `output/generated_code.py`.
