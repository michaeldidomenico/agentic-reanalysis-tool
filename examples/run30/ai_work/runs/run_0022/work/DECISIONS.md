# Methodological Decisions -- Run 0022

Project 1808: "Using social norms to decrease energy use in public housing".
Every choice below is either explicitly required by `plan_text.md` or is a
defensible interpretation of something the plan leaves silent/ambiguous.

## Data and columns (verified against `work/compact_schema.json`)
- Single file `input/raw_data/nycha_energy.csv` with columns
  `apartment_id, development, bedrooms, treatment, reading_datetime,
  cumulative_kwh, is_valid`. 1,448,832 rows, 196 apartments, 7,392 readings
  per apartment (77 days x 96 fifteen-minute intervals, 2018-08-01 00:00 to
  2018-10-16 23:45).
- `bedrooms` is stored as a zero-padded string ('EF','02',...,'07'); read as
  string to preserve 'EF'.
- 106 control / 90 treated units. Both arms present; randomization is within
  development (28 units each in developments 1-7).

## Outcomes (plan, explicit)
- Energy use is derived from the cumulative (odometer) 15-minute readings:
  `Y = cum(t1) - cum(t0)`, with for each period
  `t0 = 00:00 first day`, `t1 = 00:00 day after last day` (half-open).
- Periods (plan Table 1): baseline 2018-08-01..08-14 (14 d),
  one-week 2018-08-22..08-28 (7 d), eight-week 2018-08-22..10-16 (56 d).
- Primary outcome = **average daily** energy use = period energy / days
  (plan: "dividing aggregate energy use by the number of days in the outcome
  period"). Reported estimate is in kWh/day.

## Endpoint substitution / extrapolation (plan, explicit)
- `is_valid == 0` records are malfunctioning-sensor readings and are removed
  before deriving energy (treated as missing).
- `t0*` = first valid reading at/after `t0`; `t1*` = last valid reading before
  `t1`. `Y* = cum(t1*) - cum(t0*)`, `T* = t1* - t0*`.
- Average daily use = `Y* / (T* in days)`, which equals the plan's
  `Y* x (T/T*) / days`. This automatically handles the 15-minute endpoint
  truncation (last grid reading is 23:45) and missing endpoint readings.

## Exclusions (plan, explicit)
1. Invalid sensor readings (`is_valid == 0`) dropped from all calculations.
2. Analytic-sample coverage rule: keep units with `T* >= 0.75 * T` for the
   outcome period of interest (period-specific, so the two research questions
   may use different samples). In this dataset every unit has ~99.9% endpoint
   coverage, so no unit was removed by this rule.
3. The plan's exclusion of units sent **non-personalised letters** is NOT
   applied: the dataset contains no field indicating personalised vs
   non-personalised letters, so the rule cannot be operationalised. Documented
   as an unmodifiable limitation (plan-specified but data-absent).

## Model (plan, explicit)
- Primary model: `Y_ib = b0 + b1*T_ib + pi'*Z_ib + alpha_b + e_ib`, fitted with
  `statsmodels` OLS.
- `T_ib` = `treatment` (ITT).
- `Z_ib` = `baseline_energy_use` (baseline average daily energy use, derived by
  the same endpoint method over 2018-08-01..08-14) and
  `baseline_imputed_indicator`.
- `alpha_b` = block fixed effects = **development x bedroom_block x
  missing-baseline** (plan). `bedroom_block` built from plan Table 2:
  {EF,02,03}->1, {04}->2, {05}->3, {06,07}->4.
- Variance: **HC2** heteroskedasticity-robust SEs (plan explicit). The advisory
  `analysis_spec.json` shows `vcov_type: nonrobust`, but the plan is the source
  of truth and explicitly requires HC2, so HC2 is used.
- Two-tailed tests; no multiple-comparison adjustment (plan explicit).

## Decisions where the plan is silent/ambiguous
- **Missing-baseline indicator has no variation.** The plan defines a unit-level
  indicator for imputed baseline energy. In this dataset every one of the 196
  units has invalid (malfunctioning-sensor) baseline readings (5-25 each), so the
  indicator is 1 for all units. A constant column is collinear with the
  intercept; including it makes the design rank-deficient. It is therefore
  created (exact name `baseline_imputed_indicator`) but dropped from the
  estimation formula, and the block fixed effects reduce to
  `development x bedroom_block`. (All baseline-period grid endpoints, 00:00 Aug 1
  and 23:45 Aug 14, are valid for every unit, so no endpoint imputation is needed
  either.)
- **Singleton block cells.** Block `development=7 x bedroom_block=3` contains a
  single unit. A singleton fixed effect gives that observation leverage 1, which
  makes HC2 standard errors undefined. Such cells are dropped (1 unit), leaving
  n=195 in both models. No other block has a single treatment arm, so the
  treatment effect remains identified within blocks.
- **"Following 00:00" endpoint reading** interpreted inclusively (first valid
  reading with timestamp >= t0), the natural grid endpoint.
- **Secondary outcomes.** The plan's secondary outcomes (shorter periods; past
  the eight-week period) are only loosely specified and the raw data end exactly
  at the eight-week boundary (2018-10-16 23:45), so no post-eight-week data
  exist. Only the two fully specified primary estimands (RQ1, RQ2) are reported.
- **Values are unstandardised**: estimates are in kWh/day (not a percent/normed
  scale); the plan's model regresses raw average daily energy use.

## Headline results (see `output/results.json`)
- One week : estimate = -4.244 kWh/day (SE 0.102; 95% CI [-4.444, -4.045];
  p < 0.001; n = 195; R2 = 0.987). ~-20% vs control mean 21.08 kWh/day.
- Eight week: estimate = -4.113 kWh/day (SE 0.097; 95% CI [-4.302, -3.923];
  p < 0.001; n = 195; R2 = 0.988). ~-20% vs control mean 20.64 kWh/day.
- Negative estimate = energy reduction in the treated group.
