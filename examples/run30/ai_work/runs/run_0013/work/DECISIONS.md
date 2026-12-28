# Methodological Decisions -- run_0013

Project 1808, "Using social norms to decrease energy use in public housing".
One independent analyst's execution of `plan_text.md`. Every choice that the plan
did not fix exactly is recorded here.

## Data verified
- File: `input/raw_data/nycha_energy.csv`, 1,448,832 rows, 7 columns:
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`.
- 196 unique apartments, balanced panel of 7,392 rows each (15-minute grid,
  2018-08-01 00:00 through 2018-10-16 23:45). No duplicate timestamps and no
  missing timestamps; missingness appears only as `is_valid == 0`.
- `cumulative_kwh` is monotone non-decreasing per unit (an odometer, as the plan
  describes). Energy use over a period = difference of two cumulative readings.
- `bedrooms` values: `EF`, `02`, `03`, `04`, `05`, `06`, `07` (read as strings;
  one value was rendered as an apparent integer by the naive CSV sniffer, so the
  column was forced to `str` at load time).
- 106 control units / 90 treated units; 7 developments x 28 units.

## Outcome construction (the plan fixes the periods and formula)
- Periods taken verbatim from plan Table 1:
  - baseline: 2018-08-01 00:00 to 2018-08-15 00:00 (14 days),
  - one week: 2018-08-22 00:00 to 2018-08-29 00:00 (7 days),
  - eight week: 2018-08-22 00:00 to 2018-10-17 00:00 (56 days).
- Endpoint rule from the plan: for each unit, `t0*` = first *valid* reading
  on/after the period start; `t1*` = last *valid* reading on/before the period
  stop boundary. Observed energy `Y* = cumulative_kwh(t1*) - cumulative_kwh(t0*)`.
- The plan rescales `Y*` to the full period by `Y = Y* * (T/T*)` and then divides
  by the number of days. Because the outcome is an average *per day* this is
  algebraically identical to `avg_daily = Y* * 1440 / (t1*-t0* in minutes)`.
  This single formula was applied to every unit (it is a no-op for fully observed
  units) and to every period, giving a consistent per-day scale.
- Inclusive boundaries: a valid reading exactly at a period start/stop is used.
  The plan says `t1*` is the last reading "prior to" the stop boundary, but the
  stop boundary is itself a grid time and a reading there represents the end of
  the last day; including it changes the result by at most one 15-minute step,
  which is then removed by the `T/T*` rescaling. This is inconsequential.

## Sensor / outlier exclusion
- The plan says records believed to come from malfunctioning sensors are
  excluded and treated as missing, and that the distribution would be inspected
  (blind to treatment) to set a criterion. The dataset ships a deterministic
  sensor flag: `is_valid`. Inspection showed that **every** `is_valid == 0` row is
  a "flat" reading (its `cumulative_kwh` equals the previous reading), i.e. the
  meter did not advance -- exactly the malfunction signature described.
- Decision: treat `is_valid == 0` as the sensor exclusion rule and drop those
  rows before computing endpoint readings. I did **not** add a separate
  distribution-based (e.g. z-score / percentile) outlier filter; the provided
  flag is the operative, plan-consistent criterion and adding an ad-hoc cutoff
  would be an unjustified researcher degree of freedom.

## Analytic sample / missing-data rules
- 75% coverage rule: a unit enters the sample for an outcome if the observed
  span satisfies `T* >= 0.75 * T` for that period (the plan's explicit
  inequality; for the one-week period that is >= 7,560 of 10,080 minutes).
- Applied per research question (the plan explicitly allows the two analytic
  samples to differ). In this dataset **all 196 units meet the 75% threshold for
  all three periods**, so no unit was dropped and the two primary samples are
  identical.
- Baseline-missingness / imputation: baseline energy is available for every unit
  (valid endpoints in the baseline window), so the baseline-imputation
  indicator is identically 0. With no variation it is collinear and was dropped
  from the model (it is also absorbed by the block definition). The plan's
  same-building/development imputation procedure therefore never had to be
  invoked.
- The plan's rule to *exclude units mailed non-personalized letters* (one-week)
  or *more than two non-personalized letters* (eight-week), and the analogous
  control-unit rules, could **not** be applied: the dataset has no field
  recording personalization status or the number of letters mailed. This is
  documented in `decision_notes` for each result. Because the exclusion is not
  implementable, the estimates are straightforward ITT (all randomized units
  with adequate outcome coverage).

## Statistical model
- `OLS: outcome ~ treatment + baseline_avg_daily + C(block)`, fitted with
  `statsmodels.formula.api.ols`.
- Covariate `baseline_avg_daily` = unit baseline average daily energy use
  (Aug 1-14), as required by the plan.
- Block fixed effects: the plan defines the block as *development x bedroom size
  group x missing baseline energy use*. Bedroom size groups follow plan Table 2
  (`EF/02/03 -> 1`; `04 -> 2`; `05 -> 3`; `06/07 -> 4`). Since the
  baseline-missing stratum is all zero, the block reduces to development x
  bedroom block (28 levels), entered as `C(block)`.
- One block `7_3` contains a single unit; it is retained because the plan
  mandates block fixed effects. It contributes a nuisance dummy and does not
  affect the treatment estimate's interpretability.
- Standard errors: **HC2** heteroskedasticity-robust, exactly as the plan
  states. (The advisory `analysis_spec.json` labels the vcov "nonrobust"; the
  plan's explicit HC2 requirement controls, so HC2 was used.)
- Inference: two-tailed tests; standard 1% / 5% / 10% thresholds; no
  multiple-comparison adjustment (the plan says none is planned).

## Reported estimands
- Two confirmatory estimands, matching the plan's two primary research
  questions: ITT on average daily energy use for (a) the one week and (b) the
  eight weeks after the first letter. Units are kWh/day.
- The plan's secondary outcomes ("shorter time periods ... day, morning/
  afternoon, by week" and "past the eight week outcome period") are described
  only at the level of examples and are exploratory. The "past eight weeks"
  window has **no data** (the series ends 2018-10-16), and the "shorter time
  periods" are not operationalized in the plan, so no secondary estimand was
  invented. The exploratory by-week / attenuation analyses are beyond the
  confirmatory scope of this task.
- `p_value` is reported as `1e-300` when the model p-value underflows to 0.0, so
  the field always carries a positive float.

## Results (kWh/day)
| outcome | estimate | HC2 SE | 95% CI | n |
|---|---|---|---|---|
| one-week avg daily use | -4.241 | 0.102 | [-4.440, -4.041] | 196 |
| eight-week avg daily use | -4.110 | 0.097 | [-4.300, -3.921] | 196 |

Both are large relative to the control means (~20 kWh/day) and far exceed the
plan's ~2.5% cost-effectiveness benchmark; this dataset contains a strong
treatment signal.
