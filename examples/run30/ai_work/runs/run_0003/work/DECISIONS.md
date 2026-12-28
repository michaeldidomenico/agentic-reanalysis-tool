# Methodological Decisions — Run 0003

Project: OES 1808 — "Using social norms to decrease energy use in public housing".
Dataset: `input/raw_data/nycha_energy.csv` (15-minute cumulative-kWh WEM readings).

Every choice below is either (a) required explicitly by `plan_text.md`, or
(b) a defensible resolution of something the plan leaves silent/ambiguous.
The advisory `work/analysis_spec.json` was consulted but is **not** binding; where
it conflicted with the plan it was overridden (noted below).

---

## 1. Data structure (verified, not assumed)
- 1,448,832 rows; columns: `apartment_id`, `development`, `bedrooms`,
  `treatment`, `reading_datetime`, `cumulative_kwh`, `is_valid`.
- 196 apartments, each with a **complete** 15-minute grid of 7,392 readings
  (77 days × 96/day), spanning 2018-08-01 00:00 → 2018-10-16 23:45.
- `treatment` is constant within apartment (106 control, 90 treated).
- 7 developments × 28 units each. 4 bedroom blocks.
- `cumulative_kwh` is monotone non-decreasing per unit (odometer behaviour);
  no negative increments.
- 50,686 readings (3.5%) are flagged `is_valid == 0`; these exactly coincide with
  the zero-increment intervals. No apartment-day is entirely invalid.

## 2. Bedroom blocks — **explicit plan Table 2**
Mapped the raw codes exactly as the plan states:
`EF`→block 1, `02`→1, `03`→1, `04`→2, `05`→3, `06`→4, `07`→4.
(The plan's code→label mapping is retained verbatim even though it is offset.)

## 3. Invalid sensor readings — **explicit plan (Data Exclusion)**
`is_valid == 0` records are dropped and treated identically to missing data, per
"Excluded observations and missing data are treated the same way." All outcome
computations use only valid readings.

## 4. Energy-use transformation — **explicit plan (Transformations / Table 1)**
Period energy uses the plan's endpoint rule rather than summing 96×N intervals:
- `t0*` = first valid reading at/after the period start,
- `t1*` = last valid reading at/before the period end,
- `Y* = cumulative_kwh(t1*) − cumulative_kwh(t0*)`, `T* = t1* − t0*`,
- missing-endpoint extrapolation: `Y = Y* × (T / T*)`.
- **Average daily energy use** = `Y / (T in days)` = `Y* × 1440 / T*_minutes`
  (the window length `T` cancels). This is the analysis outcome.
Because cumulative readings are a true odometer, this is numerically identical to
summing valid 15-minute increments across the window — verified as a robustness
check (one-week difference-in-means −4.87 both ways).

Boundary inclusivity (`≥ t0`, `≤ t1`) is an inference: the plan says "following"
`t0` and "prior to" `t1`, but reading a valid boundary value exactly at the
boundary is the natural, lossless interpretation, so boundaries are inclusive.
The only consequence is that the eight-week endpoint is 2018-10-16 23:45 (no
00:00 2018-10-17 reading exists in the data), i.e. `T* = T − 15 min`.

## 5. Period definitions — **explicit plan Table 1**
- Baseline: 2018-08-01 00:00 → 2018-08-15 00:00 (14 days).
- One week: 2018-08-22 00:00 → 2018-08-29 00:00 (7 days).
- Eight week: 2018-08-22 00:00 → 2018-10-17 00:00 (56 days).
- Secondary weekly windows: consecutive 7-day blocks starting 2018-08-22.

## 6. Analytic-sample exclusion — **explicit plan (missing data)**
Exclude units with `T*/T < 0.75` (plan's 75% rule). Applied **0 exclusions** in
every period — every unit has ≥99.8% of the window observed.

## 7. Baseline covariate — **explicit plan (Z′)** + documented inference
`baseline_avg_daily` is the same endpoint-derived average daily energy use over
Aug 1–14. The plan's *day-level* imputation ("mean energy use for units of the
same size in the same building for the missing day") was implemented as a check
but never triggers: **no apartment-day is fully missing** (min 90/96 valid
readings per unit-day). Hence no baseline values were imputed.

## 8. Missing-baseline indicator — **plan explicitly includes it; definition inferred**
The plan wants "an indicator for missing baseline energy use" but the data never
require day-level imputation. I define `missing_baseline = 1` when a unit's
baseline endpoints had to be extrapolated (`T*_baseline < T_baseline`), i.e. the
baseline was not fully observed at its boundary. This flags **3 units** (1.5%).
Alternative definitions (e.g. "any invalid baseline reading") collapse to a
constant (=1 for all 196) and are therefore non-identifiable.

## 9. Block fixed effects — **plan says "development by bedroom group"; one deviation**
`α_b` is implemented as a single categorical `block = development × bedroom_block`
(28 strata; 27 identifiable after dropping the singleton cell in §10). This is the
randomization-stratum fixed effect.
The plan's parenthetical adds "by missing baseline energy use". I did **not** cross
the block with `missing_baseline` because doing so (with only 3 flagged units)
produces near-empty cells and a rank-deficient design; instead the missing-baseline
main effect is entered as a covariate, exactly as the plan's `Z′` also specifies.
This matches the randomization strata (development × bedroom) under which treatment
was assigned.

## 10. Singleton cell — documented deviation
The `development 7 × bedroom block 3` stratum contains a single control unit. With
a cell fixed effect this unit is fit with leverage 1, making HC2 weights
(`u²/(1−h)`) undefined. That one observation is dropped (n: 196→195) in every
model. This is the only unit-level exclusion; all results are stable with or
without it.

## 11. Variance estimator — **explicit plan over the advisory spec**
Plan: "Heteroskedasticity robust (HC2) standard errors will be used." →
`cov_type="HC2"`. The advisory spec's `vcov_type: "nonrobust"` is overridden.
No clustering (the plan specifies none; treatment is at the unit level).

## 12. Model / estimand — **explicit plan**
`average_daily_energy_use ~ treatment + baseline_avg_daily + missing_baseline + C(block)`.
`β_treatment` is the ITT effect of being mailed feedback letters, in kWh/day.
Two-tailed tests; 95% CIs; **no multiple-comparison adjustment** (plan states none,
given only two planned tests). Estimates reported for the two primary research
questions plus eight secondary by-week windows.

## 13. Secondary estimands — plan-mentioned, scope inferred
Plan lists secondary outcomes ("shorter time periods … by week and past the eight
week outcome period"). The data end 2018-10-16, i.e. **exactly** at the eight-week
horizon, so a "past eight weeks" estimand is not estimable and is omitted. I report
the eight individual weekly windows as the by-week secondary series.

## 14. Treatment column — inferred
The advisory spec left `treatment_column` empty. The data contain a single
randomization indicator `treatment` (0/1), which I used. Both levels survive every
filter.

---

## Headline results
| Estimand | β (kWh/day) | HC2 SE | 95% CI | n |
|---|---|---|---|---|
| One week (Aug 22–28) | **−4.234** | 0.101 | [−4.432, −4.035] | 195 |
| Eight weeks (Aug 22–Oct 16) | **−4.105** | 0.097 | [−4.294, −3.915] | 195 |

Raw difference-in-means for the one-week outcome is −4.88 kWh/day (SE 0.68), so the
precision gain comes entirely from the baseline covariate. Weekly secondary effects
range −4.04 to −4.23 kWh/day, with no evidence of attenuation over the eight weeks.
All effects are large relative to the plan's ~2.5% cost-effectiveness threshold
(baseline mean ≈ 21 kWh/day).
