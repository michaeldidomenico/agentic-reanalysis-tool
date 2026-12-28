# Methodological Decisions -- Project 1808 (NYCHA energy-feedback reanalysis)

Run: `run_0019` (independent analyst). Plan: `plan_text.md`.
Data: `input/raw_data/nycha_energy.csv` (196 apartments, 7 developments, 15-minute
cumulative-kWh readings, Aug 1 - Oct 16 2018).

Every choice below is either (a) an explicit plan requirement, or (b) a
defensible resolution of plan silence/ambiguity. Plan-explicit items are marked
**[PLAN]**.

## Estimands produced
1. **Primary RQ1** -- ITT effect of the feedback letters on average daily energy
   use during the one-week period Aug 22-28, 2018. **[PLAN]**
2. **Primary RQ2** -- ITT effect on average daily energy use during the
   eight-week period Aug 22 - Oct 16, 2018. **[PLAN]**
3. **Exploratory attenuation** -- ITT effect on average daily energy use during
   weeks 2-8 (Aug 29 - Oct 16, 2018; excludes the RQ1 window). The plan states
   exploratory analysis "will examine the attenuation of effects over time"; this
   is a single, clearly-labelled exploratory follow-up, not a planned primary test.

The plan's other secondary outcomes ("shorter time periods (e.g., day,
morning/afternoon, by week)" and "energy use past the eight week outcome period")
are not operationalised as separate estimands: they are described only loosely,
and the raw data end on Oct 16 2018, so any "past the eight-week period" outcome
is not observable. Documented rather than guessed.

## Outcome construction
- **Cumulative odometer -> period energy [PLAN].** Energy over period `[t0,t1)` =
  `cumulative_kwh(t1) - cumulative_kwh(t0)`, with `t0`/`t1` the 00:00 boundaries in
  plan Table 1: Baseline `Aug 1 -> Aug 15` (14 d); One week `Aug 22 -> Aug 29`
  (7 d); Eight weeks `Aug 22 -> Oct 17` (56 d).
- **Average daily energy use [PLAN].** Aggregate energy divided by the number of
  days in the period.
- **Missing/valid endpoints [PLAN].** The plan's rule: `t0*` = first valid reading
  at/after the start, `t1*` = last valid reading at/before the stop; `Y* =
  read(t1*) - read(t0*)`, `T* = t1* - t0*`; total energy `Y = Y* * (T/T*)`.
  I interpret "following"/"prior to" as inclusive (`>= t0`, `<= t1`) so the exact
  endpoint reading is used when it is valid. Consequently average daily use =
  `Y/T = Y*/T*`.
- **Invalid readings treated as missing [PLAN].** `is_valid == 0` rows are
  defective stuck-meter readings (cumulative value repeats, 15-min delta = 0) and
  are dropped before endpoint selection, consistent with "exclude energy use
  records ... due to malfunctioning sensors" and "excluded observations and
  missing data are treated the same way".
- **75% completeness rule [PLAN].** A unit is retained for a given outcome period
  iff `T* >= 0.75 * T`. In this dataset every unit passes for every period
  (invalid runs last only 2-4 intervals ≈ 30-60 min), so all 196 units enter.

## Baseline covariate and missing-baseline indicator
- **Baseline energy use [PLAN].** Average daily kWh over Aug 1-14, computed from
  the same endpoint rule. Included as `baseline_energy_use`.
- **Missing-baseline indicator [PLAN].** A unit-day is flagged missing only if it
  has no valid readings; per plan such days are imputed from same-size units in the
  same building (falling back to development). No unit-day is fully missing here,
  so no imputation fires and `baseline_imputed_indicator` is 0 for all units. The
  term is therefore dropped from the fitted formula (a constant would be collinear
  with the intercept). Code still implements the fallback.

## Model specification
- **Functional form [PLAN].** OLS of average daily energy use on the treatment
  indicator, baseline energy use, missing-baseline indicator, and block fixed
  effects.
- **Block fixed effects.** `block = development x bedroom_block`. The plan's
  parenthetical also lists "missing baseline energy use" as part of the block id;
  because the missing-baseline indicator is identically zero here, that dimension
  is degenerate and the block reduces to development x bedroom-block. Bedroom
  blocks follow plan Table 2 (EF/02/03 -> 1; 04 -> 2; 05 -> 3; 06/07 -> 4).
- **Variance estimator [PLAN].** Heteroskedasticity-robust **HC2** standard errors
  (`cov_type="HC2"`), as the plan explicitly requires. (The advisory spec's
  `vcov_type` field says "nonrobust" but its own note and the plan both say HC2; the
  plan governs.)
- **Two-tailed tests, thresholds 1%/5%/10% [PLAN].** No multiple-comparison
  adjustment (plan: only two planned primary tests, and week 1 is embedded in the
  8-week window).

## Sample and treatment
- **Treatment.** Single dichotomous random-assignment indicator `treatment`
  (control = 106 units, letters = 90 units), as imported per plan. Both levels
  present.
- **Non-personalized-letter exclusions.** The plan excludes units sent
  non-personalized letters (or control units missing data). The delivered data
  contain no personalized-letter or letter-count indicator and baseline data are
  essentially complete, so no unit is excluded on this basis. Documented.
- **No observations dropped** for the primary models: n_analytic = 196 for all
  three estimands.

## Data hygiene / column checks
- Columns verified against `work/compact_schema.json`: `apartment_id`,
  `development`, `bedrooms`, `treatment`, `reading_datetime`, `cumulative_kwh`,
  `is_valid`. `bedrooms` read as string to preserve leading zeros / `EF`; all
  values are in the plan's expected set.
- Development, bedrooms and treatment are constant within apartment (196 units).
- All p-values for the treatment coefficient are far below double precision and
  therefore report as `0.0` in JSON; the substantive conclusion is a precise,
  statistically significant effect.

## Result summary
| Estimand | Estimate (kWh/day) | HC2 SE | 95% CI | n |
|---|---|---|---|---|
| One week (RQ1) | -4.241 | 0.102 | [-4.440, -4.041] | 196 |
| Eight weeks (RQ2) | -4.110 | 0.097 | [-4.300, -3.921] | 196 |
| Weeks 2-8 (exploratory) | -4.092 | 0.098 | [-4.283, -3.900] | 196 |
