# Methodological Decisions — run_0002

Project: GSA/OES 1808, *Using social norms to decrease energy use in public housing* (NYCHA).
This is one independent analyst run. The analysis plan (`plan_text.md`) is the source of
truth; anything it leaves ambiguous is decided below and flagged as such.

---

## 1. Data and columns used
Raw file: `input/raw_data/nycha_energy.csv` (1,448,832 rows). Real columns (verified against
`work/compact_schema.json`): `apartment_id`, `development`, `bedrooms`, `treatment`,
`reading_datetime`, `cumulative_kwh`, `is_valid`.

- 196 apartments, 7 developments, 7 bedroom codes (`EF,02,03,04,05,06,07`), 90 treated /
  106 control. 7,392 readings per unit (15-min intervals, 2018-08-01 00:00 → 2018-10-16 23:45).
- `treatment` is constant within apartment and well balanced within development × bedroom
  blocks → unit-level ITT.

## 2. Invalid readings = missing data (plan-explicit)
The plan says excluded observations and missing data are treated the same way and that
exclusions target malfunctioning sensors. `is_valid == 0` (~3.5% of readings) are therefore
dropped before any energy computation. Interior gaps do not bias the period total because
period energy is a difference of cumulative readings.

## 3. Period energy: endpoint / extrapolation method (plan-explicit)
`cumulative_kwh` is a monotonic meter reading. For a period `[t0, t1)` (t0 = 00:00 first day,
t1 = 00:00 the day after the last day):
- `t0*` = first valid reading at/after `t0`;
- `t1*` = latest valid reading at/before `t1`;
- `Y* = kwh(t1*) − kwh(t0*)`, `T* = t1* − t0*`, and `Y = Y* × (T/T*)` with `T = t1 − t0`.

**Decision (ambiguous):** the plan says `t1*` is "prior to" 00:00 of the day after the last
day. I made the boundary **inclusive** (`<= t1`), so a valid boundary reading is used directly;
this only matters for a 15-minute difference and does not change conclusions. This same method
is used for the baseline covariate for internal consistency (the plan only spells it out for
the outcome periods).

Periods (plan Table 1):
| label | start | stop | days |
|---|---|---|---|
| baseline | 2018-08-01 00:00 | 2018-08-15 00:00 | 14 |
| one_week | 2018-08-22 00:00 | 2018-08-29 00:00 | 7 |
| eight_week | 2018-08-22 00:00 | 2018-10-17 00:00 | 56 |

Average daily energy use = period energy ÷ number of days (plan-explicit).

## 4. Analytic-sample rule: 75% completeness (plan-explicit)
A unit is retained for an estimand if `T*/T >= 0.75` for that period. **Decision:** applied
per outcome period (as the plan explicitly allows the samples to differ). In practice every
unit passes for every period (`frac >= 0.9985`), so `n = 196` for all estimands.

## 5. Baseline covariate
`baseline_energy_use` = average daily kWh over Aug 1–14, computed with the same endpoint
method (§3). The plan's baseline day-level mean imputation (same size × same building) was
**not triggered**: no unit is missing an entire baseline day, and the endpoint method already
neutralises scattered invalid readings.

## 6. Missing-baseline indicator (ambiguous → constant → dropped)
The plan specifies a covariate `baseline_imputed_indicator` (= 1 for units missing baseline
data; missing is treated the same as invalid). **Decision:** I define it as 1 if a unit has any
`is_valid == 0` reading during Aug 1–14, else 0. In this dataset **every unit has at least one
invalid baseline reading**, so the indicator is constant (= 1 for all 196 units). A constant is
collinear with the intercept, so it is computed in code but dropped from the fitted model
(matching the TASK warning about collapsing columns). No information is lost.

## 7. Block fixed effects (plan-explicit, wording disambiguated)
The plan states randomization occurred within blocks of "development by bedroom size group",
and separately describes the fixed effects as "(development by bedroom size group by missing
baseline energy use)". **Decision:** block FE = `development × bedroom_block` (interaction),
using the plan's Table 2 groups:
- block 1 = `EF,02,03` (efficiency/studio/1BR)
- block 2 = `04` (2BR)
- block 3 = `05` (3BR)
- block 4 = `06,07` (4BR/5BR)

The "missing baseline energy use" factor is constant (§6), so including it in the block would
not change the partition. 28 non-empty blocks; 27 block dummies + intercept.

**Robustness:** using additive FE (`development` + `bedroom_block`) instead of the interaction
gives virtually identical estimates (one_week −4.239 vs −4.241; eight_week −4.119 vs −4.110).

## 8. Model and variance estimator (plan-explicit)
Per estimand, OLS on the unit-level outcome:

`Y = β0 + β1·treatment + β2·baseline_energy_use + block FE + ε`

- Primary coefficient: `β1` = ITT effect of letter assignment (kWh/day).
- **HC2 heteroskedasticity-robust SE** (plan-explicit).
- Two-tailed tests; 95% CIs. No multiplicity adjustment (plan-explicit: first week is nested
  in the eight weeks and only two confirmatory tests are planned).
- p-values are t-based; for the large effects here they underflow to `0.0` in double precision
  (read as `p < 1e-300`).
- **Robustness:** clustering SEs at the development level (7 clusters) gives similar SEs
  (one_week 0.093, eight_week 0.105). Non-robust SEs are similar too.

## 9. Estimands reported
Four result objects (2 confirmatory + 2 secondary, per the plan's secondary-outcome language):
1. `one_week` — RQ1, primary.
2. `eight_week` — RQ2, primary.
3. `weeks_2_8` — secondary: eight-week window excluding the first week (attenuation/persistence).
4. `day_1` — secondary: shortest period (Aug 22, first full day).

The plan's other secondary outcomes (morning/afternoon, temperature subgroups, demographics,
"past the eight week") are not estimable here: the raw data end on 2018-10-16 (no post-period
data) and contain no household demographics or weather columns.

## 10. Results (ITT, kWh/day)
| estimand | estimate | HC2 SE | 95% CI | n |
|---|---|---|---|---|
| one_week | −4.241 | 0.102 | [−4.440, −4.041] | 196 |
| eight_week | −4.110 | 0.097 | [−4.300, −3.921] | 196 |
| weeks_2_8 | −4.092 | 0.098 | [−4.283, −3.900] | 196 |
| day_1 | −4.154 | 0.142 | [−4.433, −3.875] | 196 |

Relative to the control mean (~21.1 kWh/day one-week; ~20.7 eight-week), the point estimate is
roughly a 20% reduction — far above the plan's ~2.5% cost-effectiveness break-even.

## 11. Note on the data-generating pattern (not a modelling choice)
Daily treated-minus-control energy use is ~−0.7 kWh/day during Aug 1–14 and jumps to ~−4.8
kWh/day from Aug 15 onward. The plan deliberately sets the baseline to Aug 1–14 to avoid
treatment contamination; the pre-Aug-22 divergence is a property of the provided data and does
not affect the planned period definitions used here.
