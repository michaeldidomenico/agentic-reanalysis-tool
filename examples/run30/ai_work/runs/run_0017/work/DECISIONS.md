# Methodological Decisions — Run 0017

Plan: OES 1808, "Using social norms to decrease energy use in public housing" (NYCHA).
Data: `input/raw_data/nycha_energy.csv` (1,448,832 rows; 196 apartments × 7,392
15-minute intervals, 2018-08-01 00:00 → 2018-10-16 23:45; 7 developments).

Columns actually used (all verified against `compact_schema.json`):
`apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
`cumulative_kwh`, `is_valid`. No columns were invented.

---

## 1. What the plan fixes (followed exactly)

| Plan requirement | Implementation |
|---|---|
| Outcome = average **daily** energy use in the one-week (Aug 22–28) and eight-week (Aug 22–Oct 16) periods | `avg_daily_kwh_one_week`, `avg_daily_kwh_eight_week` |
| Baseline = Aug 1–14 | 14 daily rates, Aug 1 00:00 – Aug 15 00:00 |
| Energy = difference of cumulative WEM kWh readings, endpoint rule | first valid reading ≥ period start; last valid reading ≤ period end |
| Rescale partially observed periods, `Y = Y* × (T/T*)` | applied; equivalent to `Y*/T*` per day for an average-daily outcome |
| Keep units with `T* ≥ 0.75 × T` | applied per outcome period (RQ-specific samples) |
| Model `Y ~ β0 + β1·T + π'Z + α_b + ε` | OLS via `smf.ols` |
| `Z` = baseline energy use + baseline-imputation indicator | `baseline_daily` (+ indicator, see §4) |
| `α_b` = block FE: development × bedroom group × baseline-missing indicator | `C(block)` dummies |
| HC2 heteroskedasticity-robust SEs | `fit(cov_type="HC2")` |
| Two-tailed tests, 1/5/10% thresholds, no multiplicity adjustment | reported p-values are two-sided and unadjusted |
| Bedroom blocks (Table 2): EF/02/03→1, 04→2, 05→3, 06/07→4 | applied |

## 2. Exclusion of malfunctioning-sensor records

`is_valid == 0` rows (50,686 = 3.5 % of readings) were dropped **before** any
aggregation and treated exactly as missing data, per the plan's "Data Exclusion"
section ("Excluded observations and missing data are treated the same way").
Gaps are small (max gap between consecutive valid readings within a unit = 75 min),
no unit loses a whole day, and no negative/zero cumulative increments remain after
exclusion, so no additional ad-hoc outlier rule was needed (the plan leaves the
sensor-exclusion criterion to be judged "blind to treatment"; the data ship with an
explicit validity flag, so no invented threshold was imposed).

## 3. Endpoint / coverage rule (my reading of an ambiguous passage)

The plan defines `t0*` = first valid reading at/after 00:00 of the first day and
`t1*` = latest valid reading *prior to* 00:00 of the day after the last day. I read
"prior to" as "at or before", so a reading exactly on the scheduled stop is used
(otherwise every unit would systematically lose its last 15-minute interval).
Coverage `T*/T` is then ≥ 0.9985 for every unit in both periods, so the 75 % rule
binds for nobody.

Because the outcome is an **average daily** rate, the plan's rescaling
`Y = Y*·(T/T*)` followed by division by `T` reduces exactly to `Y*/T*`; this is what
the code computes (so partially covered units are not implicitly assumed to consume
the same *total* over a longer window).

## 4. Baseline covariate and the imputation indicator

Baseline daily energy was built **day by day** (14 daily rates per unit) and then
averaged, because the plan's imputation rule is explicitly defined "for a given
day". (A single Aug 1→Aug 15 endpoint rate correlates 0.999999 with this and differs
by at most 0.04 kWh/day.)

Plan rule implemented: a baseline day is imputed from the mean of same-building,
same-bedroom units with valid data that day (fallback: same development, any size),
and a unit-level indicator marks units with ≥1 imputed baseline day.

**Consequence in these data: no unit is missing ≥75 % of any baseline day, so no
imputation is triggered.** The indicator is therefore identically 0 for all 196
units, is perfectly collinear with the intercept, and is dropped from the model.
Blocks consequently reduce to development × bedroom-group. This preserves the
plan's model whenever imputation exists, and avoids an unestimable parameter here.
Documented as a deviation-with-reason rather than silently included.

Threshold choice (mine): a baseline *day* counts as missing when < 75 % of the day
was observed, mirroring the plan's own 75 % coverage convention for outcome
periods. Using "any missing interval" instead would flag every unit-day (invalidity
is scattered), which is clearly not the plan's intent.

## 5. Block fixed effects and the singleton block

Blocks = development (1–7) × bedroom block (1–4) × baseline-imputation indicator
(always 0) → 28 cells. One unit (apartment 187, development 7, 3-bedroom block) is
the only member of its block: its block dummy has a single 1, so its leverage is
exactly 1, its residual is 0, and the HC2 weight 0/(1−1) is undefined. A singleton
block supplies **no within-block treatment contrast**, so the unit carries no
information about β1 and was dropped from estimation → **n_analytic = 195** (90
treated, 105 control, 27 blocks, 166 residual df).

Robustness: retaining that unit (n = 196) leaves the estimates unchanged to two
decimals (−4.24, SE 0.10; −4.11, SE 0.10).

## 6. "Non-personalized letter" exclusions (not implementable → documented)

The plan excludes units that received *non-personalized* letters (because their
baseline data were missing) from the one-week analysis, and units that received >2
such letters from the eight-week analysis. The delivered data contain **no
letter-personalization variable**, and — independently — **no unit lacks baseline
data**, which is the plan's stated cause of non-personalized letters. Hence this
rule excludes nobody and the primary samples are unaffected. Flagging it here so
that the absence of these exclusions is explicit rather than an oversight.

## 7. Inference

- HC2 covariance (plan explicit). `use_t=True`: t-based p-values/CI with residual df
  (166) rather than the asymptotic normal. Difference in p-values is immaterial
  (|t| ≈ 42); CI widths differ by ~2 %. The plan asks for two-tailed tests without
  specifying the reference distribution, so the finite-sample t choice is mine.
- No clustering: treatment is assigned at the unit level, one observation per unit,
  and the plan specifies HC2, not clustered SEs. Development-level clustering would
  be over-conservative with only 7 developments.
- Effect sizes are reported in kWh/day (the model's natural scale) plus, as
  supplementary context, % of the control mean (`pct_effect_vs_control`), because the
  plan benchmarks cost-effectiveness at ≈2.5 %.

## 8. Estimands reported (4 objects in `output/results.json`)

1. `primary_itt_one_week` — RQ1 ITT, one-week period (confirmatory).
2. `primary_itt_eight_week` — RQ2 ITT, eight-week period (confirmatory).
3. `sensitivity_common_sample_one_week` — plan-specified sensitivity: common analytic
   sample (≥75 % coverage in *both* periods).
4. `sensitivity_common_sample_eight_week` — same, eight-week outcome.

Objects 3–4 are numerically identical to 1–2 because all 196 units satisfy both
coverage rules; they are reported to show the check was run, not as independent
evidence.

**Not reported, and why:**
- *Secondary outcome "past the eight-week outcome period"*: raw data end
  2018-10-16 23:45, i.e. at the end of the eight-week window — no post-period data
  exist in this delivery.
- *Secondary "shorter time periods / by week / by time of day", attenuation,
  temperature and subgroup analyses*: the plan labels these exploratory and does not
  define them; adding them would multiply unplanned tests. They are outside the
  confirmatory deliverable.
- *Imputation-at-1st/99th-percentile bounding sensitivity*: it is defined for
  units with missing/excluded outcome or baseline data; there are none.

## 9. Sanity checks performed

- §2: no negative/zero cumulative increments after dropping invalid rows; maximum
  within-unit gap 75 min.
- Weekly mean kWh/day by arm (independent cross-check of the outcome derivation):
  weeks of Aug 1 and Aug 8 ≈ 21.3 (control) vs 20.7 (treated); from the week of
  Aug 22 onward control ≈ 20.5–21.1 vs treated ≈ 15.8–16.3 — a sharp step exactly at
  the expected letter-arrival date, consistent with the model estimates.
- Unadjusted difference in means: −4.88 (one week) / −4.75 (eight weeks); baseline
  adjustment and block FE move these to −4.24 / −4.11. Dropping the baseline
  covariate (block FE only) gives −4.30 / −4.17, i.e. the baseline covariate adds
  precision without driving the result.
- Baseline balance: control 21.36 vs treated 20.66 kWh/day (difference −0.70,
  SE ≈ 0.75) — no material imbalance.

## 10. Headline results

| Estimand | ITT (kWh/day) | HC2 SE | 95 % CI | p | n |
|---|---|---|---|---|---|
| One week | −4.243 | 0.102 | [−4.444, −4.042] | 7.1e−90 | 195 |
| Eight weeks | −4.112 | 0.097 | [−4.303, −3.921] | 3.3e−91 | 195 |

≈ −20 % of the control mean in both periods; far beyond the plan's 2.5 %
cost-effectiveness benchmark, and the eight-week effect is slightly smaller in
magnitude than the one-week effect.
