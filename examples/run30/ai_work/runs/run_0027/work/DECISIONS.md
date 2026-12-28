# Methodological Decisions -- run_0027

Analysis of project 1808 ("Using social norms to decrease energy use in public
housing"; NYCHA energy-feedback letters). This file records every choice that the
analysis plan left ambiguous, silent, or vague.

## 1. Data and unit of analysis

- **Raw file**: `input/raw_data/nycha_energy.csv` (1,448,832 rows, 7 columns:
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`).
- **Unit of analysis**: the housing unit, identified by the pair
  (`development`, `apartment_id`) -- 196 units total. `apartment_id` is unique
  within the data, but the pair is used to be safe. Every unit has exactly 7,392
  readings (77 days x 96 fifteen-minute intervals), covering 2018-08-01 00:00
  through 2018-10-16 23:45 with no missing rows.
- **Treatment**: 90 units treated (1), 106 control (0); constant within unit and
  present in both arms in 27 of 28 development x bedroom-block cells.
- **Bedrooms coding**: values are `EF`, `02`-`07`. An apparent integer `3` seen
  under default `pandas` type inference is a mixed-dtype parsing artifact of the
  string `03`; reading the column with `dtype=str` shows only the intended codes.

## 2. Bedroom blocks (plan Table 2)

Block assignment follows the plan exactly:
`EF,02,03 -> block 1`; `04 -> block 2`; `05 -> block 3`; `06,07 -> block 4`.

## 3. Outcome construction (plan "Transformations of Variables")

- **Periods** use the plan's Table 1 endpoints: `t0` = 00:00 on the first day,
  `t1` = 00:00 on the day *following* the last day. The window is treated as
  half-open `[t0, t1)`.
  - Baseline energy use: Aug 1 - Aug 14 (14 days).
  - One-week outcome: Aug 22 - Aug 28 (7 days).
  - Eight-week outcome: Aug 22 - Oct 16 (56 days).
  - Weekly secondary windows: 8 consecutive 7-day periods embedded in Aug 22 - Oct 16.
- **Endpoints**: `t0*` = first valid reading at/after `t0`; `t1*` = last valid
  reading strictly before `t1`. `T* = t1* - t0*`; `Y* = cumulative_kwh(t1*) -
  cumulative_kwh(t0*)`.
- **Scaling**: `Y = Y* x (T / T*)` is applied to every unit (the plan's formula
  for partially-observed endpoints). Because endpoint readings are taken at
  00:00 and 23:45, `T*` is 15 minutes short of `T` for essentially all units, so
  this inflates each total by ~0.15%; the adjustment is uniform and leaves the
  ITT contrast essentially unchanged. `Y` is divided by the number of days in the
  window to obtain **average daily energy use (kWh/day)**, the plan's outcome.
- **"Following 00:00"** is interpreted as `>= t0` (a reading stamped exactly at
  midnight counts). This is a defensible reading of the plan.

## 4. Exclusion / missing-data handling

- **Invalid sensor rows** (`is_valid == 0`, 50,686 rows) are treated the same as
  missing data, per the plan ("Excluded observations and missing data are treated
  the same way"). They are dropped *before* endpoint selection, so endpoints are
  always valid readings. No unit lost so many readings that an endpoint was
  unavailable.
- **75% coverage rule**: units are retained when `T* >= 0.75 x T` for the
  outcome period of interest. Every one of the 196 units satisfies this for the
  one-week and eight-week windows (minimum coverage fraction 0.9985 and 0.9993
  respectively), so **n = 196 for every model** and no unit is excluded.
- **Non-personalized-letter exclusions** (plan: exclude units sent
  non-personalized letters from the one-week model, and units sent >2
  non-personalized letters from the eight-week model): the raw data contain **no
  field** indicating whether a unit received a personalized letter or how many
  letters were personalized. This exclusion is therefore **not implementable**
  and is skipped. This is a data limitation, not an analytic choice.
- **Extreme-value / malfunctioning-sensor screening**: the plan says to *examine*
  the distribution and choose criteria, but prescribes none. I rely solely on the
  provided `is_valid` flag and apply no further trimming, to avoid post-hoc,
  outcome-dependent exclusions. The covered units have plausible energy values
  (baseline mean ~21 kWh/day, no negative or physically impossible values; sensor
  readings are monotone non-decreasing for all 196 units).

## 5. Baseline covariate and imputation indicator

- **`baseline_energy_use`** = average daily kWh over Aug 1 - Aug 14, computed with
  the same endpoint logic.
- **`baseline_imputed_indicator`** (plan: per-day mean imputation for missing
  baseline days, with a dichotomous flag): I checked every unit x baseline-day
  cell. **No unit is missing an entire baseline day** (minimum 82 valid readings
  per unit-day), so no imputation is needed and the indicator is identically 0
  for all units. It is therefore omitted from the fitted formula (a constant
  column is collinear with the intercept); the derived column is still named
  exactly `baseline_imputed_indicator` in code. Because there is no missing-baseline
  variation, the plan's block definition ("development by bedroom size group by
  missing baseline energy use") collapses to **development x bedroom_block**.

## 6. Statistical model

- **Estimator**: OLS via `statsmodels.formula.api.ols`.
- **Specification** (plan's primary model):
  `Y_i = b0 + b1*treatment + baseline_energy_use + block FE + e_i`, with
  `block FE = C(development) * C(bedroom_block)` (interaction fixed effects =
  development x bedroom size group). 30 estimated parameters.
- **Standard errors**: **HC2** heteroskedasticity-robust, exactly as the plan
  states. Note the advisory `analysis_spec.json` lists `vcov_type: nonrobust`;
  this is overridden because the plan explicitly requires HC2 and the plan is the
  source of truth. (`treatment_column` is also blank in the spec; the plan clearly
  names `T_ib` = random-assignment-to-letter indicator = the `treatment` column.)
- **Parameter of interest**: `b1`, the ITT effect of being mailed letter(s).
- **Inference**: two-tailed tests; 95% confidence intervals. No multiple-comparison
  adjustment (plan: none needed for the two primary tests).

## 7. Secondary and non-estimable outcomes

- **"Shorter time periods ... by week"**: operationalized as eight consecutive
  weekly ITT models across Aug 22 - Oct 16, using the identical specification,
  covariates, block FE and HC2 SEs. These are exploratory and unadjusted, as the
  plan requests. Week 1 coincides with the one-week primary outcome (identical
  numbers).
- **"Past the eight-week outcome period"**: **not estimable** -- the supplied raw
  data terminate on 2018-10-16 23:45, the last day of the eight-week window, so no
  post-period observations exist. Reported as a null result rather than fabricated.

## 8. Results summary (average daily kWh; negative = energy savings)

| Outcome | Estimate | HC2 SE | 95% CI | p | n |
|---|---|---|---|---|---|
| One week (primary) | -4.244 | 0.102 | [-4.444, -4.045] | <0.001 | 196 |
| Eight weeks (primary) | -4.113 | 0.097 | [-4.302, -3.923] | <0.001 | 196 |

The adjusted ITT estimates (-4.24 and -4.11 kWh/day) are slightly smaller in
magnitude than the unadjusted group differences (-4.88 and -4.75), because the
treated group had modestly lower baseline energy use. Effects are very precise
(baseline energy use explains ~98.7% of outcome variance) and stable across the
eight weekly windows (-4.05 to -4.24), with no evidence of attenuation.
