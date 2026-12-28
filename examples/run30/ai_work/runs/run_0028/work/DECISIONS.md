# Methodological Decisions — Run 0028

Project 1808, "Using social norms to decrease energy use in public housing".
Data: `input/raw_data/nycha_energy.csv` — 196 apartments × 7,392 fifteen-minute
cumulative kWh readings (2018-08-01 00:00 → 2018-10-16 23:45), 7 developments,
treatment indicator balanced 0/1 (98 control units, 98 treated units).

Everything the plan states explicitly was implemented as written. This file records
every choice the plan left open, plus the checks that showed several plan-implied
operations are degenerate on this dataset.

---

## 1. Data screening / record exclusions (plan: "Data Exclusion")

The plan says malfunctioning-sensor exclusions are chosen by inspecting the
treatment-blind distribution of readings. Diagnostics (computed in
`output/generated_code.py::screen_sensors`):

| Diagnostic | Value |
|---|---|
| interval records | 1,448,832 |
| negative increments of the cumulative series | 0 |
| zero increments | 50,686 |
| records flagged `is_valid == 0` | 50,686 |
| `is_valid == 0` ⟺ zero increment | True (exact identity) |
| cumulative kWh range | 0.1251 – 2,598.86 |

Decision: every unit's cumulative series is monotonically non-decreasing (no sensor
resets, no negative increments, no implausible jumps or out-of-range values), so the
only exclusion criterion needed is the file's own `is_valid` flag. **`is_valid == 0`
records are dropped and treated as missing**, never as zero consumption, and this is
applied before any period aggregation, as the plan requires ("Excluded observations
and missing data are treated the same way").

50,686 / 1,448,832 = **3.50% of interval records** are invalid; every unit has between
213 and 310 invalid records (3.5% ± 0.2%), so the exclusions are evenly spread rather
than concentrated in a few apartments.

Because the invalid records are exactly flat (duplicate) readings, dropping them does
not change any cumulative level — it only removes candidate endpoints.

## 2. Construction of period energy use (explicit in plan, but two ambiguities)

Plan rule used (Table 1 + endpoint subsection):

* `t0 = 00:00` on the first day, `t1 = 00:00` on the day after the last day;
* `t0*` = first **valid** reading at/after `t0`; `t1*` = last **valid** reading
  strictly before `t1`; `T* = t1* − t0*`;
* `Y_T = Y* × (T / T*)`, and average daily use = `Y_T / (days in period)`
  = `Y* × 1440 / T*_minutes`.

Ambiguities resolved:

1. **"Following 00:00" is read as "at or after 00:00"** (inclusive). The data always
   contain a reading exactly at 00:00 for every unit, so inclusive vs. strict
   interpretation changes nothing here; documented for reproducibility.
2. **Units with `T* = 0`** are impossible in this file (every unit has a reading on
   every 15-minute grid point); such units would have been dropped as fully missing.
3. **Extrapolation factor `T/T*`** is applied at the *period* level (one factor per
   unit-period), as the plan writes it, not day by day.

Periods actually used: baseline 2018-08-01 00:00 → 2018-08-15 00:00 (14 d);
one week 2018-08-22 00:00 → 2018-08-29 00:00 (7 d); eight weeks 2018-08-22 00:00 →
2018-10-17 00:00 (56 d). The eight-week `t1` (2018-10-17 00:00) is one grid point
past the end of the file (last reading 2018-10-16 23:45), which the plan's `t1*`
rule handles exactly: `t1*` = 2018-10-16 23:45, coverage ≈ 0.9994.

Average daily use is expressed in **kWh per day**, in levels (no log transform —
the plan specifies a linear model on average daily energy use). Relative effects are
reported descriptively in `model_summary` / `decision_notes` only.

## 3. Analytic sample and the 75% coverage rule (explicit)

Plan: keep units with `T* ≥ 0.75 T` for the outcome period **in question** (the two
primary samples may differ), applied before model fitting.

Observed minimum coverage: **0.9970** (one week) and **0.9994** (eight weeks).
Therefore **no unit is excluded** and both primary samples are the full 196 units.
The rule is implemented and applied in code (not bypassed) so the samples would have
differed had coverage been poorer.

Consequence: the plan's "same analytic sample for both questions" sensitivity check
is numerically identical to the primary analysis (all 196 units qualify for both
periods), so it is not reported as a separate estimate — that would duplicate the
same numbers.

## 4. Baseline covariate and the missing-baseline indicator

The plan prescribes a *per-day* imputation: for a unit missing baseline energy for a
given day, impute the mean of units of the same size in the same building (or
development if all same-size units are missing), and set a day-level missing
indicator.

Implementation (`baseline_covariate`):

* daily use per unit-day = `(last valid − first valid reading within the calendar day)
  × 1440 / span_minutes`; a **unit-day counts as observed only if ≥ 75% of that day
  is covered** by valid readings (same threshold logic as the period rule, applied
  to the 1,440-minute day = 1,080 minutes);
* missing unit-days imputed by mean over units with the same `bedrooms` code in the
  same `development` on that day, falling back to the development-day mean;
* `baseline_energy_use` = mean of the 14 daily values (observed + imputed);
* `baseline_imputed_indicator` = 1 if the unit needed ≥ 1 imputed baseline day.

Result: **every unit observes all 14 baseline days** (`baseline_days_observed`
min = 14) and `baseline_imputed_indicator` is identically 0 for all 196 units.

Handling of the constant indicator: a constant regressor is perfectly collinear with
the intercept. Rather than let statsmodels silently drop a column via a
rank-deficient design, the code builds `baseline_imputed_indicator`, verifies that it
is constant, and **omits it from the design matrix** (documented in
`model_summary`). It would have been included automatically had any unit needed
imputation. The building-level ("same size in same building") granularity could not
be used because the file carries only `development`, not building — the plan's own
development fallback is therefore the granularity actually used, and it is moot here.

Choice of a daily-mean covariate rather than a single baseline-period endpoint span
(both are defensible readings of "average daily energy use during the baseline
period"): the day-level mean is 21.0434 kWh/day and the single-span version is
21.0415 kWh/day; the two agree to r = 0.999999 (max absolute difference 0.037
kWh/day), and the ITT estimate moves only from −4.2445 to −4.2441 kWh/day. The choice
is immaterial; the day-level version is used because it is the construction the plan's
per-day imputation rule presupposes.

## 5. Block fixed effects and the collinearity with the missing indicator

Plan says block FE are "development by bedroom size group by missing baseline energy
use", while `Z'` separately includes the missing-baseline indicator. Those two
specifications are mutually redundant (the indicator is absorbed by the block
dummies).

Decision: blocks = **development × bedroom group** (Table 2 mapping: EF/02/03 → 1,
04 → 2, 05 → 3, 06/07 → 4), and the missing-baseline indicator stays a covariate.
This matches the plan's randomisation statement ("randomization occurred within
blocks (development by bedroom size group)") and keeps the block definition
independent of a variable that is constant here anyway.

Resulting design: 28 blocks (7 developments × up to 4 bedroom groups), all with both
arms except block `7_3` (1 unit, control only). That singleton block contributes no
within-block treatment contrast but is retained (the plan specifies no exclusion for
it) and is absorbed by its own dummy. n = 196 in both models.

## 6. Estimation and inference

* Estimator: OLS (`statsmodels.formula.api.ols`), as specified.
* Treatment: `treatment` (0/1) — no recoding.
* Variance estimator: **HC2**, exactly as the plan requires
  ("Heteroskedasticity robust (HC2) standard errors will be used").
  Note: the advisory `work/analysis_spec.json` says `vcov_type: "nonrobust"`; that
  contradicts the plan text, so the plan wins and non-robust SEs are reported only as
  a sensitivity note in `decision_notes` (they are ~5% smaller).
* Degrees of freedom: `n − k` from the fitted model (166). The reported p-value is a
  two-tailed t test on that df. (statsmodels' HC2 covariance with the default normal
  approximation underflows to exactly 0.0 for |t| > ~38; the explicit t-based
  p-value, 6.8e-90 / 3.3e-91, is what is stored so the JSON does not contain a
  misleading 0.)
* Confidence intervals: 95%, t-based, from `model.conf_int()`.
* No multiple-comparison adjustment (plan explicitly says none, two tests planned).
* No clustering of SEs in the primary specification (plan specifies HC2); block
  clustering is reported as a sensitivity (~2× larger SE, inference unchanged).

## 7. Secondary / exploratory / unavailable outcomes

* The plan's secondary outcomes ("shorter time periods … and past the eight week
  outcome period") are not operationalised as separate estimands here: the file ends
  at 2018-10-16 23:45, i.e. **there is no post-eight-week data**, and the "by week /
  by time of day" analyses are explicitly labelled exploratory in the plan. Two
  confirmatory estimands (one-week, eight-week ITT) are therefore reported, matching
  the plan's "only two statistical tests are planned".
* Plan exclusions for units sent non-personalised letters could not be applied: the
  file contains no letter-personalisation or mailing-compliance variable
  (`apartment_id`, `development`, `bedrooms`, `treatment`, `reading_datetime`,
  `cumulative_kwh`, `is_valid` only). All 196 units are retained.
* The plan's bounding sensitivity (impute missing/excluded data at the 1st/99th
  percentile of same-size-same-building units) is also degenerate: no unit-period
  fails the coverage rule, so there is nothing to bound.

## 8. Deliverables and reproduction

* `output/generated_code.py` — self-contained; run `python3 output/generated_code.py`
  from the run workspace root. Paths are resolved relative to the script, data are
  read from `input/raw_data/nycha_energy.csv`.
* `output/results.json` — JSON array, one object per estimand (2 primary estimands),
  each with `outcome, estimate, standard_error, p_value, n_analytic,
  confidence_interval, model_summary, estimand, decision_notes` (plus two
  convenience fields, `outcome_period` and `coverage_min`).
* Not persisted, but asserted at fit time: `treatment` retains both levels, no
  bedroom code is unmapped, `is_valid == 0` ⟺ zero increment.

## 9. Headline numbers (for orientation)

| Outcome period | ITT β (kWh/day) | HC2 SE | 95% CI | p | n |
|---|---|---|---|---|---|
| One week (Aug 22–28) | −4.2441 | 0.1017 | (−4.4435, −4.0447) | 6.8e-90 | 196 |
| Eight weeks (Aug 22–Oct 16) | −4.1121 | 0.0966 | (−4.3016, −3.9227) | 3.3e-91 | 196 |

Control means are 21.12 and 20.67 kWh/day, so the relative reductions are about
−20.1% and −19.9% — well beyond the plan's ~2.5% cost-effectiveness threshold.
`R² ≈ 0.987` in both models, driven mainly by the baseline covariate (r ≈ 0.91 with
the outcomes).
