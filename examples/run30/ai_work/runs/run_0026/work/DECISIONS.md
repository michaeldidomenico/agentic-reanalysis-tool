# Methodological Decisions — Run 0026

Project 1808: *Using social norms to decrease energy use in public housing*.

This file records every choice not fully pinned down by `plan_text.md`, together
with the reasoning. The plan is the source of truth; where it is silent or
ambiguous I made the defensible choice described below.

## 1. Data and unit of analysis
- Source: `input/raw_data/nycha_energy.csv` — 1,448,832 rows; columns
  `apartment_id, development, bedrooms, treatment, reading_datetime,
  cumulative_kwh, is_valid`.
- 196 units, each observed at a complete 15-minute grid from
  2018-08-01 00:00 to 2018-10-16 23:45 (7,392 readings/unit). No timestamp gaps.
- Unit of analysis = apartment (`apartment_id`), matching the plan's
  "aggregate to the unit level for the outcome periods".

## 2. Malfunctioning-sensor readings (`is_valid == 0`)
- The plan says to exclude records due to malfunctioning sensors and to treat
  excluded observations identically to missing data.
- Inspection shows that when `is_valid == 0`, `cumulative_kwh` holds the previous
  value (15-minute increment = 0); the next valid reading resumes normally with
  no catch-up. So the energy for those intervals was never recorded.
- **Decision:** treat every `is_valid == 0` reading as missing and exclude its
  increment from the period mean. ~3.5% of readings are invalid per unit; invalid
  runs are short (max 4 consecutive intervals).
- No additional distribution-based outlier trimming was applied. The plan leaves
  the criterion to be chosen after examining the distribution; the supplied
  `is_valid` flag is the data provider's own malfunction indicator, and all
  increments are strictly non-negative (no resets/negatives), so no second
  criterion was warranted.

## 3. Period endpoints and the Y = Y* × (T/T*) extrapolation
- Periods (plan Table 1): baseline 00:00 Aug 1 → 00:00 Aug 15 (14 d);
  one-week 00:00 Aug 22 → 00:00 Aug 29 (7 d);
  eight-week 00:00 Aug 22 → 00:00 Oct 17 (56 d).
- The eight-week stop (00:00 Oct 17) is one step beyond the last reading
  (Oct 16 23:45); following the plan, the latest available reading is used and
  the observed energy is rescaled by T/T*.
- Because invalid readings carry zero increments, the observed cumulative
  difference over a period equals the sum of valid 15-minute increments, so
  rescaling by T/T* is **algebraically identical** to multiplying the mean valid
  15-minute increment by 96 to obtain average daily use. I implemented it in this
  equivalent, numerically stable form: `avg_daily = mean(valid increment) × 96`.
  This is the plan's estimator, not a departure from it.

## 4. Average daily energy use
- Outcome = average daily kWh (`Y`), per the plan ("dividing aggregate energy use
  by the number of days in the outcome period"). With the extrapolation above it
  equals mean valid increment × 96 for every period, so it is independent of the
  number of days used only for reporting.

## 5. Baseline covariate
- `baseline_avg_daily` = average daily energy use over Aug 1–14, derived the same
  way as the outcomes.
- Baseline missing-data imputation (plan: impute a missing baseline *day* as the
  mean of same-size units in the same building): no unit-day in the baseline
  window has zero valid readings (minimum unit-day completeness 93.75%), so no
  day-level imputation was required.
- The plan's baseline-missing indicator was still constructed (flag = any baseline
  day with no valid reading). It equals 0 for all 196 units, i.e. has **no
  variation**, so it cannot enter the regression as a separate regressor. It is
  retained inside the block fixed effects (see §6).

## 6. Randomisation-block fixed effects (α_b)
- The plan specifies the model
  `Y = β0 + β1·T + π'Z + α_b + ε`, with blocks defined two slightly different ways
  in the text: "development by bedroom size group" (randomisation blocks) and,
  in the α_b definition, "development by bedroom size group by missing baseline
  energy use".
- **Decision:** follow the explicit α_b definition — `block =
  development × bedroom_block × baseline_imputed_indicator`. Because the missing
  indicator is nested within these blocks, its main effect is absorbed by the
  block dummies (this is exactly what the plan's block definition accomplishes).
  In this dataset the missing indicator is constant 0, so the block reduces to
  `development × bedroom_block` (7 × 4 = 28 cells, all non-empty).
- Bedroom blocks (plan Table 2): {EF, 02, 03} → 1; {04} → 2; {05} → 3;
  {06, 07} → 4.
- `Z` therefore contains the baseline average daily energy covariate; the
  missing-baseline indicator is carried by α_b (collinear if entered separately).

## 7. Treatment variable
- `treatment` (0/1) is the randomisation indicator, both levels present
  (90 treated, 106 control). β1 is the intent-to-treat (ITT) effect.
- The plan excludes units sent non-personalised letters / control units with
  missing data. No "non-personalised letter" or letter-count field exists in the
  data, so this rule is not applicable and was not operationalised.

## 8. Analytic-sample exclusion (≥75% observed)
- The plan excludes units missing more than 75% of the outcome period:
  `T*/T ≥ 0.75`, where `T*` is the observed (valid) time. I used the fraction of
  15-minute intervals in the period with a valid increment.
- Applied separately to each research question (the plan permits the samples to
  differ). In practice every unit has ≥95.8% valid data, so **0 units were
  excluded** and n = 196 for both models.
- The plan's alternative "same sample for both periods" is a sensitivity check;
  since no unit is excluded here it is identical to the primary sample and is not
  reported separately. Percentile-bounded imputation is likewise moot (no unit
  drops out).

## 9. Inference
- `statsmodels` `smf.ols` with `cov_type="HC2"`, exactly as the plan requires
  (heteroskedasticity-robust HC2). Two-tailed tests; the plan makes no multiple-
  comparison adjustment for the two primary tests, so none is applied.
- `standard_error`, `p_value`, and the confidence interval all come from the HC2
  covariance matrix; the interval is the 95% CI.

## 10. Number of reported estimands
- Two confirmatory estimands are reported, one per primary research question:
  the one-week and the eight-week ITT effects on average daily energy use.
- The plan's remaining outcomes are explicitly **secondary/exploratory**
  ("energy use during shorter time periods (e.g., day, morning/afternoon, by
  week) and past the eight week outcome period"). The plan fixes neither the
  windows nor the models for these, so they are not reported as separate
  confirmatory estimands.
- The "past the eight week outcome period" outcome is also not estimable: the
  data end on 2018-10-16 23:45, exactly at the end of the eight-week window, so
  there is no post-eight-week data.

## 11. Software / reproducibility
- Python: pandas + statsmodels. Script: `output/generated_code.py`.
- Results: `output/results.json`.

## Headline results
| Outcome | Estimate (kWh/day) | HC2 SE | p | n | 95% CI |
|---|---|---|---|---|---|
| One week (Aug 22–28) | −4.338 | 0.105 | <0.001 | 196 | (−4.544, −4.133) |
| Eight weeks (Aug 22–Oct 16) | −4.290 | 0.101 | <0.001 | 196 | (−4.488, −4.093) |

Both effects correspond to roughly a 20% reduction relative to the control mean
(~21.6 kWh/day), far larger than the plan's ~2.5% cost-effectiveness threshold.
