# Methodological decisions — project 1808 (NYCHA energy-feedback letters)

Run: `run_0021`. One independent analyst's reading of `plan_text.md`. Every choice
below is either an explicit plan requirement (marked **[plan]**) or my own
defensible decision where the plan is silent/ambiguous (marked **[choice]**).
Script: `output/generated_code.py` (re-runs end-to-end in ~9 s).

---

## 1. Data and variable verification

- Single raw file, `input/raw_data/nycha_energy.csv`: 1,448,832 rows, 196 apartments,
  7 developments, 77 days (2018-08-01 00:00 → 2018-10-16 23:45) at 15-minute resolution.
- Columns used, all verified against `work/compact_schema.json`:
  `apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid`. No columns were invented.
- `bedrooms` is read as a **string** (`dtype={"bedrooms": "string"}`): the raw file stores
  codes `EF, 02, 03, 04, 05, 06, 07` and the leading zeros / `EF` are meaningful
  (the schema's `int64` inference would destroy them).
- Unit-level attributes (`development`, `bedrooms`, `treatment`) are constant within
  `apartment_id` (verified); no duplicate `(apartment_id, reading_datetime)` rows.
- Treatment: 106 control / 90 treated units; both levels present in every analysis.

## 2. Energy construction from cumulative WEM readings

- **[plan]** `cumulative_kwh` is odometer-like; energy over a period is
  `Y = cum(t1) − cum(t0)`, with `t0 = 00:00` on the first day and `t1 = 00:00` on the day
  after the last day (plan Table 1).
- **[plan]** Endpoint repair: `t0*` = first *valid* reading at/after period start,
  `t1*` = latest *valid* reading at/before period end; `Y* = cum(t1*) − cum(t0*)`,
  `T* = t1* − t0*`; proportional extrapolation `Y = Y* × (T / T*)`.
- **[choice]** Because `Y*` is measured over exactly `T*`, dividing by `T*` implements the
  extrapolation and the daily average simultaneously:
  **average daily kWh = (cum(t1*) − cum(t0*)) / (T* in days)**. This is algebraically
  `Y/T` under the plan's extrapolation and avoids re-introducing the nominal period
  length for partially observed units.
- **[choice]** The data end at `2018-10-16 23:45`, so for the eight-week period
  `t1* = 2018-10-16 23:45` and `T* = 55.99` days (`T*/T = 0.9998`) for every unit. The
  plan's `t1*` rule is applied literally rather than substituting a nominal 56 days.
- **[plan/choice]** Readings with `is_valid == 0` (50,686 rows, 3.5%) are dropped **before**
  endpoint selection, i.e. invalid readings are treated as missing (plan: excluded records
  and missing data are treated the same). All 196 units retain ≥99.9 % coverage in every
  period, so this never triggers exclusion.
- **[plan]** Malfunctioning-sensor screen: I inspected the distribution of energy use blind
  to treatment. Among valid consecutive 15-minute readings the increments are strictly
  positive (min 0.0747, max 0.4357 kWh) and every unit's counter is monotone; there are no
  negative increments, resets, zero-increments or implausible spikes. **No additional
  ad-hoc outlier exclusion rule was applied** — the only exclusion is `is_valid == 0`.
  (Adding an arbitrary percentile-based screen would be a discretionary choice with no
  support in the observed distribution.)

## 3. Observation periods

| Period | Window | Days (T) |
|---|---|---|
| Baseline | 2018-08-01 00:00 → 2018-08-15 00:00 | 14 **[plan]** |
| One week (RQ1) | 2018-08-22 00:00 → 2018-08-29 00:00 | 7 **[plan]** |
| Eight week (RQ2) | 2018-08-22 00:00 → 2018-10-17 00:00 | 56 **[plan]** |

**[choice]** Secondary/exploratory weekly windows are the eight consecutive 7-day blocks
inside the eight-week period (Aug 22–28, Aug 29–Sep 4, …, Oct 10–16).

## 4. Baseline covariate and missing-baseline indicator

- **[choice]** `baseline_energy_use` = mean of the 14 **unit-day daily rates** over Aug 1–14
  (each day's rate = (last−first valid reading in that calendar day)/span in days). I used
  equal-weighted daily rates rather than the period-level `cum(Aug 15)/cum(Aug 1)` total
  divided by 14 because (a) the plan calls the covariate "average daily energy use during
  the baseline period", and (b) daily rates are the unit of the plan's day-level imputation
  rule, so covariate and imputation are built on the same quantity. The difference between
  the two constructions is negligible here (all units observed ≥99.9 % of the baseline).
- **[plan]** Baseline imputation rule: a missing unit-day is imputed with the mean daily
  energy of units **of the same size in the same building** with valid data that day,
  falling back to development if all same-size units are missing.
- **[choice]** The raw data contain **no building identifier** — only `development`
  (7 levels). I therefore defined the imputation cell as **development × exact bedroom code**
  (`EF/02/03/…/07`). This is the finest geographic granularity the data support and is the
  plan's stated fallback unit.
- **Outcome of the imputation:** every one of the 196 × 14 = 2,744 baseline unit-days had
  ≥82 valid readings, so **zero unit-days were imputed** and
  `baseline_imputed_indicator = 0` for all units.
- **[choice]** Consequence: `baseline_imputed_indicator` is constant, hence collinear with
  the intercept/block dummies. It is kept in the code and in the covariate list, but it is
  dropped at fit time (reported in `model_summary.covariates_dropped_constant`) instead of
  letting `pinv` return an arbitrary 0/0 coefficient. The plan's intent (adjust for
  differences between imputed and non-imputed units) is vacuous in this dataset.
- The plan asks for a *per-day* missing indicator; the model statement asks for a *single*
  "indicator for missing baseline energy use". Had any day been imputed I would have used a
  single indicator = 1 if any baseline day was imputed (documented intent), since only one
  indicator enters the regression.

## 5. Bedroom blocks (blocking variable)

- **[plan]** Table 2: block 1 = EF, 02, 03; block 2 = 04; block 3 = 05; block 4 = 06, 07.
  Implemented exactly; 196 units -> 7 developments × 4 blocks = 28 cells (one cell, dev 7 /
  block 3, contains a single control unit; it is retained and simply contributes no
  within-block treatment contrast).

## 6. Estimand and statistical model

- **[plan]** Primary model: `Y_ib = β0 + β1·T_ib + γ'Z_ib + α_b + ε_ib`, with
  `Y` = average daily energy use, `T` = `treatment`, `Z` = baseline average daily energy +
  missing-baseline indicator, `α_b` = block FE, β1 = ITT effect.
- **[plan]** Block FE are defined as **development × bedroom-size group × missing baseline
  energy use**. I built `block_id = dev × bedroom_block × baseline_imputed_indicator`
  (because the indicator is constant, `block_id` collapses to development × bedroom_block).
- **[plan]** HC2 heteroskedasticity-robust standard errors, two-tailed tests, no
  multiplicity adjustment across the two primary outcomes. Implemented with
  `smf.ols(...).fit(cov_type="HC2")`.
  *Note:* the advisory `work/analysis_spec.json` lists `"vcov_type": "nonrobust"`, but its
  own `notes` say "OLS with robust standard errors (HC2)" and the plan explicitly requires
  HC2 — the plan governs, so HC2 is used. For reference the nonrobust SEs are nearly
  identical (0.097 vs 0.102 for the one-week estimate; 0.090 vs 0.097 for eight-week).
- **[choice]** Analysis is unweighted OLS on unit-level averages (one row per unit), as the
  plan specifies unit-level aggregation; no unit weights (all units contribute one
  observation period each).
- **[choice]** `p_value` is the two-sided normal-tail p-value from the HC2 covariance.
  For the primary estimates |z| ≈ 42, so the normal tail underflows in double precision and
  `p_value` is reported as 0.0; `model_summary.log10_p_value` (≈ −379 / −395) documents that
  the true p is < 1e-300.
- **[choice]** Confidence interval = 95 %, `β1 ± t(0.975, df_resid)·SE_HC2` from
  `model.conf_int()`; lower/upper reported to 6 dp.

## 7. Analytic sample and exclusions

- **[plan]** Exclude units with data for <75 % of the outcome period of interest
  (`T*/T < 0.75`), applied separately for the 7-day and 56-day outcomes.
  **Result: 0 of 196 units excluded for either primary outcome** (minimum observed coverage
  0.9998 for both), so `n_analytic = 196` for both primary estimands and the plan's
  "same units for both questions" sensitivity sample is *identical* to the primary sample —
  that sensitivity check is therefore a no-op and is not reported as a separate estimand.
- **[plan]** Exclusions for units sent non-personalized letters (and for control units with
  missing data) could **not** be implemented: the raw data contain no letter-type /
  personalization / mailing-completeness field. Only the random-assignment arm
  (`treatment`) is available. This is documented in every `decision_notes` string; the
  estimand is consequently a pure ITT by assignment arm.
- **[plan]** 1st/99th-percentile bounding imputation and per-period missing-outcome
  imputation sensitivity analyses were likewise moot: no unit failed the coverage rule and
  all outcome endpoints were recoverable within 15 minutes of the nominal endpoints.

## 8. Secondary / exploratory estimands

The plan lists secondary outcomes qualitatively ("day, morning/afternoon, by week, past the
eight-week period"). **[choice]** I produced the eight **week-by-week ITT estimands** inside
the eight-week window (attenuation-over-time analysis, which the plan's exploratory section
names explicitly), each with the same model, the same HC2 SEs, and the period-specific 75 %
coverage rule. Week 1 reproduces the primary one-week estimate by construction (documented
in its `decision_notes`). Time-of-day ("morning/afternoon") and post-eight-week outcomes
were **not** estimated: the plan gives no operational definition of morning/afternoon, and
the raw data end on 2018-10-16, so no post-eight-week period exists.

## 9. Robustness checks (not separate estimands; diagnostics only)

One-week and eight-week ITT estimates under alternative specifications (all n = 196):

| Specification | One week β (SE) | Eight week β (SE) |
|---|---|---|
| **Primary: baseline + block FE, HC2** | **−4.243 (0.102)** | **−4.112 (0.097)** |
| No covariates | −4.879 (0.683) | −4.748 (0.672) |
| Baseline covariate only | −4.244 (0.095) | −4.123 (0.089) |
| Block FE only (no baseline) | −4.299 (0.336) | −4.167 (0.331) |
| Development FE only | −4.244 (0.096) | −4.121 (0.090) |
| HC3 instead of HC2 | −4.243 (0.115) | −4.112 (0.110) |
| Clustered by development | −4.243 (0.093) | −4.112 (0.105) |
| Primary with nonrobust SE (spec default) | −4.243 (0.097) | −4.112 (0.090) |
| Log–log (≈ % effect) | −20.6 % | −20.3 % |

The estimate is invariant to the covariate/FE/SE choices; only precision changes.

## 10. Interpretation notes for the synthesis step

- Effects are in **kWh/day**; negative = saving. As a share of the control mean the primary
  effects are ≈ −20.1 % (one week) and −19.9 % (eight week) — far beyond the plan's ~2.5 %
  cost-effectiveness threshold.
- Units are the unit of analysis and the unit of randomization; each appears once.
- Plotting daily group means (blind diagnostic, not in the script output) shows the treated
  arm diverging from the control arm on 2018-08-15, i.e. before the first letter's expected
  arrival (2018-08-21). The plan-defined analysis window (baseline Aug 1–14, outcomes from
  Aug 22) is nonetheless respected exactly; this observation is recorded because it suggests
  the synthetic/observed contrast is not strictly post-mailing, and it does not affect any
  estimate reported here.
- Model R² ≈ 0.99 because baseline energy use is an extremely strong predictor (r ≈ 0.91
  with the one-week outcome); this is expected with unit-level cumulative meters and does
  not indicate over-fitting of the treatment contrast (30 parameters for 196 units).
