# Methodological Decisions -- run_0024

Project 1808: "Using social norms to decrease energy use in public housing"
(NYCHA energy-feedback letters). Independent analyst; workspace run_0024.

This file records every choice that the analysis plan did not fully pin down.
Explicit plan requirements (periods, endpoint rule, 75% rule, HC2, model form)
are followed as written and are noted where relevant.

## Data
- Single raw file `input/raw_data/nycha_energy.csv`: 1,448,832 rows = 196
  apartments x 77 days x 96 fifteen-minute readings (Aug 1 - Oct 16, 2018).
  Columns: `apartment_id`, `development`, `bedrooms`, `treatment`,
  `reading_datetime`, `cumulative_kwh`, `is_valid`.
- `cumulative_kwh` is a monotonic odometer reading (verified: no negative
  first differences, no duplicate timestamps). Energy use = difference of two
  readings, per the plan.

## Decisions
1. **Treatment of invalid readings.** The plan states malfunctioning-sensor
   records are excluded and "treated the same way" as missing data. I map
   `is_valid == 0` to missing (NaN) before any energy calculation and never use
   invalid readings as endpoints. `is_valid == 1` is fully valid.

2. **Bedroom blocks.** Raw `bedrooms` is a string code. Per plan Table 2:
   `EF/02/03 -> 1` (efficiency, studio, 1BR), `04 -> 2`, `05 -> 3`,
   `06/07 -> 4`. No units failed to map (196/196).

3. **Outcome computation (endpoint rule).** For a period `[t0, t1)`:
   `t0*` = first valid reading >= t0; `t1*` = last valid reading <= t1;
   observed energy `Y* = kwh(t1*) - kwh(t0*)` over span `T*`;
   period total `Y = Y* * (T / T*)` (plan's extrapolation);
   average daily use `= Y / T_days = Y* / T* * 1440` kWh/day.
   No unit had zero valid readings in any period.

4. **75% analytic-sample rule.** A unit enters a period's sample only if
   `T* >= 0.75 * T`. Result: 0 units excluded in either the one-week or the
   eight-week period (minimum span fractions were ~0.999). The analytic sample
   is therefore all 196 units for both primary outcomes, with 90 treated and
   106 control.

5. **Eight-week endpoint.** The plan's eight-week window ends at
   `00:00 Oct 17, 2018`, but the data end at `2018-10-16 23:45`. Per the plan's
   missing-endpoint rule I use the latest valid reading <= `00:00 Oct 17`
   (i.e., `Oct 16 23:45`); `T*` is 15 minutes short of `T` and the total is
   extrapolated accordingly. This applies equally to all units and does not
   bias the treatment contrast.

6. **Baseline covariate construction.** Baseline = Aug 1 - Aug 14 (plan
   Table 1). I build it at the daily level as the plan describes: each day's
   energy = `kwh(next 00:00) - kwh(day 00:00)`; a day is "missing" when either
   bounding midnight reading is invalid. Missing days are imputed as the mean
   daily energy of **same-`bedrooms` units in the same `development`** on that
   day (the dataset has no building identifier, so `development` is used as the
   building proxy), falling back to the `development x bedroom_block` mean, then
   the overall mean. `baseline_energy_use` = mean of the 14 imputed daily
   values. Result: 24 units had >= 1 imputed baseline day
   (172 none, 2 one, 20 two, 1 three, 1 four).

7. **Missing-baseline indicator.** The plan specifies a per-day missing
   indicator and a single "indicator for missing baseline energy use" in the
   model. I collapse to one unit-level indicator,
   `baseline_imputed_indicator = 1` if >= 1 baseline day was imputed, else 0
   (24 units = 1). This matches the model's single-indicator term.

8. **Fixed effects / block.** Randomization was within `development x bedroom
   size group`; I encode this as the interaction block
   `development:bedroom_block` (28 cells) rather than separate main effects.
   The plan's parenthetical also lists "missing baseline energy use" inside the
   block. Because the missing indicator is *already* a model covariate (Z'),
   adding it to the block as well is collinear and would create singleton
   cells; I therefore keep the missing indicator as a covariate and use the
   randomization block for the fixed effects. Sensitivity fits that fold the
   missing indicator into the block give essentially identical treatment
   estimates and SEs (one-week -4.21, eight-week -4.06), so this choice is not
   material.

9. **Variance estimator.** The plan explicitly requires heteroskedasticity-
   robust HC2 standard errors. (The advisory spec labels vcov "nonrobust", but
   the plan is authoritative and the spec's own notes say HC2.) All reported
   SEs/CI/p use `cov_type="HC2"`.

10. **p-values.** With t ~ 40 and residual df = 151, the two-tailed normal/t
    tail underflows in float64 and `statsmodels` returns 0.0. I recompute
    `p = 2 * t.sf(|t|, df_resid)` with scipy so the reported p is a real,
    non-zero number (~1e-86). These extreme values reflect a very large,
    low-noise effect in this dataset.

11. **Estimands reported.** The two planned primary estimands (ITT of letter
    assignment on average daily energy use, one week and eight weeks). The plan
    mentions secondary/exploratory outcomes (shorter windows, past eight weeks,
    subgroups) but does not specify them precisely, and no data exist after
    Oct 16; I do not report those. Both primary outcomes are reported without
    multiple-comparison adjustment, as the plan requires.

12. **No exclusion of non-personalized-letter units.** The plan excludes units
    sent non-personalized (missing-data) letters, but the data contain no field
    identifying letter personalization; under the endpoint method the baseline
    days that would have triggered those letters are handled by imputation and
    the indicator. No unit is dropped on this basis.

13. **Confidence intervals** are 95% Wald intervals from the HC2 covariance
    (`model.conf_int()`).

## Result summary
- One week:  ITT = **-4.235** kWh/day (SE 0.107; 95% CI -4.444, -4.025;
  p = 3.6e-86; n = 196).
- Eight weeks: ITT = **-4.108** kWh/day (SE 0.103; 95% CI -4.309, -3.907;
  p = 6.8e-87; n = 196).
Both point to a substantial reduction in average daily energy use among
residents mailed feedback letters.
