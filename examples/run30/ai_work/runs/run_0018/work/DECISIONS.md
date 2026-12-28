# Methodological Decisions — run_0018

Project 1808 (NYCHA social-norm energy feedback letters). This file records every
choice not fixed by explicit plan language. Where the plan is silent or the
advisory `analysis_spec.json` conflicts with the plan, the **plan text** wins.

## Data
- Single raw file `nycha_energy.csv` (1,448,832 rows). Columns used:
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`. All are real columns; none invented.
- 196 apartments x 7,392 rows each = a complete 15-minute grid from
  `2018-08-01 00:00` through `2018-10-16 23:45` (77 days). There are **no
  missing timestamp rows**; missingness appears only as `is_valid == 0`
  (50,686 rows; ~3.2% within unit), at which points the cumulative odometer
  freezes (delta = 0).
- Unit-level covariates (`development`, `bedrooms`, `treatment`) are constant
  within `apartment_id` — verified.

## Estimands produced (2)
- The plan defines exactly **two** confirmatory research questions and states
  "only two statistical tests are planned": (1) one-week average daily energy
  use, (2) eight-week average daily energy use. I therefore produce **two**
  result objects.
- `analysis_spec.json` lists four entries, but entries 3 and 4 are the
  plan's *exploratory/secondary* outcomes and are not operationally defined
  ("shorter time periods (e.g., day, morning/afternoon, by week)"; "past the
  eight week outcome period"). Moreover the raw data end on 2018-10-16, so no
  data exist past the eight-week window. These were not turned into single
  estimands.

## Treatment variable
- `analysis_spec.json` has an empty `treatment_column` (extractor artifact).
  The plan is explicit that the model's `T_ib` is "an indicator for random
  assignment to the letter group"; the data column is `treatment` (0/1, 106
  control / 90 treated units). Used `treatment`.

## Outcome derivation (primary choice)
- WEM readings are cumulative kWh (odometer). Period energy =
  `reading(t1) - reading(t0)` over `[t0, t1)` as in the plan, with
  `t0 = 00:00` of the first day and `t1 = 00:00` of the day after the last day
  (plan Table 1):
  - baseline: 2018-08-01 00:00 -> 2018-08-15 00:00 (14 days)
  - one week: 2018-08-22 00:00 -> 2018-08-29 00:00 (7 days)
  - eight week: 2018-08-22 00:00 -> 2018-10-17 00:00 (56 days)
- Only `is_valid == 1` readings are used (plan: excluded observations are
  treated the same as missing).
- Endpoint rule follows the plan: `t0*` = first valid reading at/after `t0`;
  `t1*` = last valid reading at/before `t1`. The 00:00 reading on 2018-10-17
  does not exist in the raw data, so the eight-week `t1*` resolves to
  2018-10-16 23:45.
- **Rescaling (chosen interpretation).** Because invalid intervals freeze the
  odometer, a naive endpoint difference omits their energy. The plan states the
  extrapolation "assumes the average energy use over the observed period is the
  same as over the missing periods." I implement this at the level of *valid
  observation time*: each valid reading after the first represents one
  15-minute interval, so
  `avg_daily = raw_energy / ((n_valid - 1) * 15 / 1440)`.
  This estimates each unit's mean daily rate over valid intervals and
  extrapolates it over the whole period.
  *Alternative literal reading:* the plan also defines `T* = t1* - t0*` (span,
  not valid time), giving `Y = raw_energy * (T / T*) / n_days`. With sporadic
  (non-contiguous) invalidity the span is ~the full period, so that reading
  effectively treats missing intervals as zero use and attenuates means by
  ~2-4%. I judged valid-time rescaling more faithful to the plan's stated
  assumption and less biased; the two differ by <1% in the treatment effect.
- Missingness summary justifies no other handling: each unit retains
  98.1-99.6% of baseline readings, 95.4-99.3% of one-week readings, and
  94.9-96.5% of eight-week readings. No unit approaches the 75% exclusion
  threshold.

## Baseline covariate and imputed-baseline indicator
- `baseline_energy_use` = average daily energy use (kWh/day) over
  Aug 1-14, computed exactly like the outcomes.
- Plan's per-day imputation (mean of same-size units in same building) would be
  triggered only for a *fully missing* baseline day. Checking Aug 1-14 day by
  day (excluding the 00:00 Aug-15 closing endpoint), **no** unit-day is fully
  missing (min 90/96 valid readings per unit-day).
- Consequently `baseline_imputed_indicator == 0` for all 196 units and the
  column is constant. I create it but **drop it from the model** (TASK.md
  pitfall: collapsed covariates/categoricals). The plan's block factor
  "development by bedroom size group by missing baseline energy use" therefore
  reduces to development x bedroom size group.

## Block fixed effects
- Plan: `alpha_b` are block fixed effects = development x bedroom-size group x
  missing-baseline indicator ("randomization occurred within blocks
  (development by bedroom size group)"). I implement the interaction
  `C(development) * C(bedroom_block)` (full interaction = one fixed effect per
  block), not the additive main effects that `analysis_spec.json` lists. The
  interaction is the plan's explicit by-block definition and fully absorbs
  within-block variation.
- Bedroom blocks (plan Table 2): EF/02/03 -> 1; 04 -> 2; 05 -> 3; 06/07 -> 4.
- The interaction yields 28 development x block cells (some singletons); all
  are estimable, and the treatment effect is unchanged if block FE are omitted
  (-4.344 vs -4.338 for week 1).

## Exclusions
- Invalid sensor readings (`is_valid == 0`) excluded from the numerators (already
  handled by using valid readings only).
- Plan's >75%-missing exclusion: `T* >= 0.75 T`. No unit is excluded under any
  reading of `T*`; **n_analytic = 196** for both estimands.
- Plan's exclusions for units sent non-personalized letters / >2
  non-personalized letters cannot be applied: the raw data contain no
  personalization/letter-count column. Documented; no exclusions made.

## Model and inference
- OLS via `statsmodels.formula.api.ols`, exactly the plan's linear model:
  `Y ~ treatment + baseline_energy_use + C(development)*C(bedroom_block)`.
- **HC2 heteroskedasticity-robust SEs** as explicitly required by the plan.
  (`analysis_spec.json` says "nonrobust"; the plan text is authoritative and
  explicitly says "Heteroskedasticity robust (HC2) standard errors will be
  used.")
- 95% confidence intervals from the HC2 Wald covariance.
- Two-tailed tests; no multiple-comparison adjustment (plan: only two planned
  tests, one week embedded in eight).
- Very large |t| makes statsmodels' survival function underflow to 0.0; in that
  case the two-sided p-value is recomputed as `2 * t.sf(|t|, df_resid)` for a
  non-zero representable value.

## Results (average daily energy use, kWh/day)
- One week:  estimate = -4.338, SE = 0.105, p = 2.4e-89, 95% CI
  [-4.544, -4.133], n = 196.
- Eight week: estimate = -4.290, SE = 0.101, p = 3.4e-91, 95% CI
  [-4.488, -4.093], n = 196.
- Negative = reduction in energy use under treatment. Magnitudes correspond to
  ~20% of the control mean (~21.6 kWh/day); note this is much larger than the
  plan's ~2.5% cost-effectiveness benchmark.
