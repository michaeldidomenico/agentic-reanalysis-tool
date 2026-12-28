# Methodological Decisions — Run 0029

Project 1808: *Using social norms to decrease energy use in public housing*
(NYCHA energy-feedback letters). Analyst: independent run 0029.

The analysis plan (`plan_text.md`) is the source of truth. Everything the plan
states explicitly is followed exactly; every gap is resolved below with a
defensible choice. Where the advisory `analysis_spec.json` conflicts with the
plan, the **plan wins** (noted explicitly).

---

## 1. Data and reading structure

- **File:** `input/raw_data/nycha_energy.csv` — 1,448,832 rows, 196 apartments,
  7 developments, 77 days (2018-08-01 … 2018-10-16), 96 fifteen-minute readings
  per apartment-day.
- **Columns used (verified against the raw file, not the sample-based
  `compact_schema.json`):** `apartment_id`, `development`, `bedrooms`,
  `treatment`, `reading_datetime`, `cumulative_kwh`, `is_valid`.
  - The schema's `sample_values` are misleading (e.g. it shows `bedrooms == 3`
    and constant `development`/`treatment`); the actual file has `bedrooms` as
    strings (`EF`,`02`…`07`) and non-constant development/treatment. I read the
    true dtypes directly from the CSV.
- **`bedrooms`** is read as a string. Plan Table 2 values `EF`,`02`,`03`,`04`,
  `05`,`06`,`07` map to **bedroom blocks**: `EF/02/03→1`, `04→2`, `05→3`,
  `06/07→4`.
- **Cumulative counter:** `cumulative_kwh` is monotone non-decreasing
  (0 negative diffs). Exactly the 50,686 rows with `is_valid == 0` are
  *duplicate* readings (current value == previous value; the counter did not
  advance), i.e. sensor "stuck" readings.

## 2. Treatment of invalid / malfunctioning readings

- Plan: "Excluded observations and missing data are treated the same way."
- **Decision:** drop all `is_valid == 0` rows before any computation; valid rows
  only are used to locate period endpoints and read the counter.
- Because energy is obtained by *endpoint differencing* of the cumulative
  counter, interior stuck readings do not bias the period total regardless.

## 3. Outcome construction (primary and secondary)

Energy use over a period was computed exactly as the plan specifies:

- Nominal endpoints (plan Table 1):
  - baseline: start `2018-08-01 00:00`, stop `2018-08-15 00:00` (14 days)
  - one week: start `2018-08-22 00:00`, stop `2018-08-29 00:00` (7 days)
  - eight week: start `2018-08-22 00:00`, stop `2018-10-17 00:00` (56 days)
- For each apartment, `t0*` = first valid reading with `t0 ≤ t < t1`; `t1*` =
  last valid reading in `[t0, t1)`. Period ledger `Y* = cum(t1*) − cum(t0*)`.
- **Partial endpoints / missing span** are extrapolated linearly:
  `Y = Y* × (T / T*)`, with `T` the nominal span and `T* = t1* − t0*` (in
  minutes). Average daily use = `Y / days`.
- **Rationale:** the plan defines `t1` as 00:00 of the day *following* the last
  day, so the last reading inside a period is 23:45 of the last day; the reading
  exactly at `t1` is excluded. This makes `T*` at most `T − 15 min` for complete
  units, and the linear extrapolation restores the nominal span.

## 4. Analytic sample / exclusions

- Plan rule: include units with `T* ≥ 0.75 × T` for the outcome period of
  interest (missing data for more than 75% of the period ⇒ exclude).
- **Result:** *no* unit fails this rule in any period. Minimum observed spans:
  baseline `T*=20,145 min` (nominal 20,160), one week `10,050` (10,080), eight
  week `80,595` (80,640). Counting *valid readings* instead of span gives the
  same conclusion (min valid fraction ≈ 95%). Therefore **n_analytic = 196**
  for every estimand.
- Plan's exclusions for *non-personalized letters* (units missing ≥1 letter
  period ⇒ excluded from one-week; >2 ⇒ excluded from eight-week): **the raw
  data contain no per-letter personalization field**, so this rule cannot be
  operationalized. The only observable proxy for "non-personalized" is missing
  sensor data, which is handled by the 75% rule above. Documented as a
  data-driven limitation.
- Plan's "same sample for both primary questions" sensitivity check: because
  the one-week and eight-week analytic samples are already identical (all 196
  units), this check is **moot** and equals the primary analysis.
- Plan's 1st/99th-percentile-bound imputation sensitivity: there are no missing
  unit-level outcomes to impute, so this check is **moot** as well.

## 5. Model specification

Plan's primary model:

```
Y_ib = β0 + β1·T_ib + π'·Z_ib + α_b + ε_ib
```

- **Outcome `Y`:** average daily energy use (kWh/day) for the period.
- **Treatment `T`:** `treatment` (0/1). `treatment_column` was left blank in the
  advisory spec; the plan text names the letter-assignment indicator, which is
  the `treatment` column (verified: both levels present, 106 control / 90
  treated).
- **Covariates `Z`:** `baseline_daily` (unit average daily energy over
  2018-08-01…2018-08-14) and a missing-baseline indicator
  (`baseline_missing`). No unit had missing baseline data, so `baseline_missing`
  is 0 for all units (documented, kept in the block definition).
- **Block fixed effects `α_b`:** `development × bedroom_block × baseline_missing`
  (28 non-empty blocks), constructed as a single categorical `block_id`.
  **Note:** because the block nests the missing-baseline status, a standalone
  `baseline_missing` term in `Z` would be perfectly collinear with the block
  FE; I therefore carry the missing-baseline information *through the block
  fixed effects* and do not add a redundant column. This matches the plan's
  definition of `α_b`.
- **Variance estimator:** **HC2** heteroskedasticity-robust standard errors — as
  stated explicitly in the plan. *This overrides the advisory spec's
  `vcov_type: nonrobust`.*
- Fitted with `statsmodels.formula.api.ols` + `.fit(cov_type="HC2")`.
- **No clustering:** the plan does not call for clustered SEs; randomization was
  within blocks, absorbed by the block FE.

## 6. Outputs and estimands

`output/results.json` contains **10 result objects**:

1. **Primary RQ1** — ITT effect on average daily energy use, one week.
2. **Primary RQ2** — ITT effect on average daily energy use, eight weeks.
3–10. **Secondary** — week-by-week ITT effects (weeks 1–8) using the identical
   model, to characterize attenuation over the eight-week period (plan's
   "shorter time periods … by week" secondary analysis).

Each object carries: `outcome, estimate, standard_error, p_value, n_analytic,
confidence_interval, model_summary, estimand, decision_notes`.

- 95% confidence intervals are the HC2 normal/t-based intervals from the model.
- Several p-values underflow IEEE-754 doubles (|t| is very large); these are
  reported with a **1e-300 floor** rather than `0.0`, and the t-statistic is
  included in `model_summary` so the magnitude is recoverable.

## 7. Things intentionally **not** done

- No multiple-comparison adjustment (plan: only two confirmatory tests; the
  first week is embedded in the eight weeks).
- No additional outlier trimming of outcomes: the plan makes sensor-based
  exclusion exploratory ("examine the distribution … blind to treatment status")
  and specifies no numeric threshold; the 15-minute distributions are plausible
  (baseline mean ≈ 21.0, one-week ≈ 18.9, eight-week ≈ 18.5 kWh/day) with no
  impossible values. Ad-hoc trimming would be an unprincipled choice.
- "Past the eight-week period" secondary outcome could not be estimated: the
  data end 2018-10-16, the last day of the eight-week period.

## 8. Headline results

| Estimand | Estimate (kWh/day) | HC2 SE | 95% CI | n |
|---|---|---|---|---|
| One week (Aug 22–28) | −4.244 | 0.102 | [−4.444, −4.045] | 196 |
| Eight weeks (Aug 22–Oct 16) | −4.113 | 0.097 | [−4.302, −3.923] | 196 |

Both are large and negative (≈ −18% to −20% vs. control), far exceeding the
plan's ~2.5% cost-effectiveness threshold. Week-by-week estimates are stable
(≈ −4.0 to −4.2 kWh/day) with no evidence of attenuation.
