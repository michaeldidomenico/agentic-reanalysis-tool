# Methodological Decisions — project 1808 (social-norms energy feedback, NYCHA)

One independent reanalysis of `nycha_energy.csv` (1,448,832 rows; 196 units; 7 columns:
`apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
`cumulative_kwh`, `is_valid`) following `plan_text.md`.

## What the plan required explicitly (followed exactly)
- Two primary outcomes: average **daily** energy use over (a) one week, Aug 22–28, 2018 and
  (b) eight weeks, Aug 22–Oct 16, 2018; baseline period Aug 1–14, 2018 (plan Table 1).
- Odometer transformation: energy over a period = `kwh(t1) − kwh(t0)`, with
  `t0 = 00:00` on the first day and `t1 = 00:00` on the day after the last day; for units with
  missing endpoint readings, `t0*` = first valid reading at/after period start, `t1*` = last
  valid reading strictly before period stop, `T* = t1* − t0*`, and
  `Y = Y* × (T / T*)`.
- Bedroom blocks (Table 2): block 1 = EF/02/03, block 2 = 04, block 3 = 05, block 4 = 06/07.
- Model: `Y_ib = β0 + β1·T_ib + π′Z_ib + α_b + ε_ib`, with `T_ib` = randomized `treatment`,
  `Z_ib` = baseline energy use + imputed-baseline indicator, `α_b` = block fixed effects
  (development × bedroom group).
- **HC2 heteroskedasticity-robust SEs**, two-tailed tests, thresholds 1% / 5% / 10%, no
  multiple-comparison adjustment (one week is nested in eight weeks, only two planned tests).
- Coverage rule: include units with `T* ≥ 0.75·T` for the outcome period of interest.
- Estimand: ITT effect of being mailed the letters (all 196 units are analysed as randomized;
  no per-protocol/complier analysis).

## Choices the plan left open (and how I resolved them)

1. **Level of the outcome.** The plan says "average daily energy use" but never fixes the unit
   of the dependent variable. I used kWh per day = `(kwh(t1*) − kwh(t0*)) / T* × 1440`, i.e.
   the observed consumption *rate* over the observed span, which is algebraically identical to
   `Y/T` in the plan's extrapolation formula and avoids any dependence on slightly truncated
   endpoint spans. Consequences: the estimate is in kWh/day (negative = savings), and the tiny
   `T/T*` rescaling (≤0.3%) is applied implicitly once rather than to every unit's total.

2. **Endpoint conventions.** `t0*` = first valid reading *at or after* period start (the plan
   writes "following"), `t1*` = last valid reading *strictly before* period stop. The
   cumulative reading at exactly 00:00 on the start day is therefore used when valid (all
   units), and the final 15-minute interval before the stop boundary is not counted. This
   shortens `T*` by 15 minutes for fully observed units and is the plan's intended handling.

3. **What `is_valid == 0` means and how it is used.** I inspected the flagged rows (blind to
   treatment): they are *stuck* readings equal to the previous 15-minute value
   (`Δkwh == 0` in 100% of flagged rows, vs. never in valid rows), i.e. the sensor-malfunction
   signature the plan anticipates. Flagged readings are treated as missing: dropped before
   endpoint selection and before baseline day aggregation. Because readings are cumulative,
   dropping interior flagged readings does not lose energy (the odometer difference spans the
   gap) — a sensitivity re-fit using all rows including flagged ones reproduces the estimates
   (one week −4.243 vs −4.244 kWh/day; eight weeks −4.112 both).

4. **Sensor-outlier exclusions beyond `is_valid`.** The plan says to examine the distribution
   of energy use, blind to treatment, to set exclusion criteria. After removing flagged rows,
   per-interval increments are strictly positive, unimodal and bounded
   (min 0.075, median 0.195, max 0.436 kWh/15 min) with no zero/negative jumps or resets, so
   **no additional value-based trimming was applied**. Documented instead of inventing a cut.

5. **Missing-baseline imputation.** Coded exactly as planned (day-level: mean of same
   development × same bedroom-size units with valid data on that day, fallback to development
   mean, plus the day-level missing indicators). **It never triggered**: every unit has valid
   data on all 14 baseline days (`span = 20,145` of 20,160 minutes for all 196 units), so
   `baseline_imputed_indicator` is 0 for all units. A constant covariate is collinear with the
   intercept, so it was dropped from the design matrix (keeping it would make the design
   singular and produce a meaningless 0/NaN coefficient). It is still computed in the code
   under its exact name. The dropout rule ("exclude units sent non-personalized letters" /
   "control units with missing data") also binds nobody: there is no missing outcome data at the
   unit/period level, so no unit is excluded on that basis.

6. **Coverage rule outcome.** All 196 units satisfy `T* ≥ 0.75·T` in every period analysed
   (one week: minimum span 10,050 of 10,080 min; eight weeks: 80,595 of 80,640 min). Hence the
   analytic sample is identical (n = 196) for both primary questions and no sensitivity
   "common sample" variant is needed.

7. **Block fixed effects.** Blocks = development × bedroom block, giving 28 blocks
   (7 developments × up to 4 bedroom groups). The plan's parenthetical adds "× missing baseline
   energy use" to the block definition; since the missing indicator is constant zero here, that
   interaction would simply reproduce the same 28 blocks. One block (development 7 × 3-bedroom)
   contains a single control unit; it was **retained** (the dummy absorbs it exactly and it has
   no influence on β1 — refitting without it gives the identical estimate to 4 decimals).
   Blocks with only one treatment arm (e.g. dev 1 × 4/5-bedroom) are also retained; they
   contribute a control (or treated) mean but no treatment contrast.

8. **Variance estimator.** The advisory `analysis_spec.json` says `vcov_type: "nonrobust"` and
   leaves `treatment_column` empty; that conflicts with the plan's explicit
   "Heteroskedasticity robust (HC2) standard errors will be used". **The plan wins**: HC2.
   (`treatment` is the only randomization indicator in the data and is constant within unit.)

9. **Secondary estimands.** The spec lists "shorter time periods" and "past the eight-week
   period". The data file ends 2018-10-16 23:45, i.e. exactly at the end of the eight-week
   period, so a post-eight-week outcome **cannot be computed** (documented, not fabricated).
   The "shorter period" secondary is operationalised as the plan's own attenuation analysis:
   average daily energy use in **week 4** (Sep 12–18) and **week 8** (Oct 10–16) of the mailing
   period, fitted with the identical model. These are labelled secondary/exploratory.

10. **Reported inference.** 95% CIs come from the model's t distribution with 166 residual
    degrees of freedom. Two p-values underflow double precision (|t| ≈ 40) and are reported as
    `1e-300` with an explicit note (`p < 1e-300`). No multiplicity adjustment (per plan); the
    secondaries are flagged exploratory and are not used to qualify the primary conclusions.

## Robustness checks (not in results.json, for transparency)
One-week / eight-week ITT estimates (kWh/day):

| specification | one week | eight weeks |
|---|---|---|
| main (HC2, baseline covariate, dev × bedroom FE) | −4.244 (SE 0.102) | −4.112 (SE 0.097) |
| no baseline covariate | −4.300 (0.336) | −4.167 (0.331) |
| development FE only | −4.245 (0.096) | −4.122 (0.090) |
| no block FE (treatment + baseline only) | −4.246 (0.095) | −4.123 (0.089) |
| classical (non-robust) SE | −4.244 (0.097) | −4.112 (0.091) |
| HC3 SE | −4.244 (0.115) | −4.112 (0.110) |
| all rows incl. flagged, unadjusted diff | −4.880 | −4.748 |

Baseline energy is balanced across arms (control 21.36, treatment 20.67 kWh/day) and is highly
predictive of the outcome (r = 0.91), so the covariate + block FE specification is the most
efficient of the set; conclusions are insensitive to the alternatives.

## Interpretation
Both pre-registered tests reject at the 1% level: the letters are associated with about
−4.2 kWh/day, i.e. roughly 20% of the control mean (21.1 kWh/day one week; 20.7 kWh/day eight
weeks). This is far above the plan's ~2.5% cost-effectiveness benchmark. The secondary
week-by-week estimates (−4.11 in week 4, −4.07 in week 8) show no attenuation over the mailing
period; if anything the effect is stable, so the eight-week estimate is not driven by a
short-lived first-week response.
