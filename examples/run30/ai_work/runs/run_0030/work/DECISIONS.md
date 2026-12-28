# Methodological Decisions — run_0030 (Project 1808)

Independent reanalysis of the NYCHA energy-feedback study. The plan
(`plan_text.md`) is the source of truth; everything below is either an explicit
plan requirement or a documented discretionary choice where the plan is silent,
vague, or not identifiable in the delivered data.

## Data
- Single raw file `nycha_energy.csv` (1,448,832 rows; 196 apartments; 7
  developments; 15-minute cumulative-kWh WEM readings, Aug 1 – Oct 16 2018).
- Columns verified against `compact_schema.json`: `apartment_id`, `development`,
  `bedrooms` (read as string: `EF, 02, 03, 04, 05, 06, 07`), `treatment`,
  `reading_datetime`, `cumulative_kwh`, `is_valid`.
- Every apartment has the full 7,392 intervals; missingness exists only through
  `is_valid == 0` (50,686 records). Those invalid rows repeat the previous
  cumulative value (zero increment), so they are sensor faults, not real usage.

## Exclusions
- **Sensor faults (plan, explicit).** Records with `is_valid == 0` are treated as
  missing and are removed before computing endpoints. Because readings are
  cumulative, only the *endpoint* valid readings matter for a period total.
- **75%-coverage rule (plan, explicit).** Units must cover `T* >= 0.75 * T` of a
  period. Implemented via the endpoint method below; **no unit was excluded**
  (minimum coverage across all periods was ~0.997).
- **Non-personalized-letter exclusions (plan, explicit) — NOT APPLIED.** The plan
  excludes units sent non-personalized letters (resp. >2 for eight-week). No
  field identifies personalized/non-personalized letters, and no plausible proxy
  exists, so this exclusion is unimplementable and was skipped.
- **Singleton randomization block (discretionary).** `development 7 x bedroom
  block 3` contains exactly one unit. A size-1 block has leverage 1, making HC2
  undefined and the design rank-deficient. This control unit contributes no
  within-block treatment information, so it was dropped. Analytic n = **195**
  (105 control, 90 treated) for every model.

## Outcome construction (plan Table 1 + endpoint rule)
- Period energy = `cumulative_kwh(t1*) - cumulative_kwh(t0*)`.
- `t0*` = first valid reading at/after 00:00 on the first period day; `t1*` =
  last valid reading at/before 00:00 on the day after the last period day.
  (The plan's fallback wording says "following"/"prior to"; I read the 00:00
  endpoint itself as usable when present, which is the only reading consistent
  with the tabulated endpoints and avoids flagging all 196 units as imputed.)
- **Extrapolation (plan, explicit):** `Y = Y* x (T / T*)`. Applied whenever
  coverage < 100% (e.g. the eight-week period always ends at Oct 16 23:45 because
  data stop before Oct 17 00:00, a ~0.02% extrapolation).
- **Average daily energy use** = period total / number of days (7 for one week,
  56 for eight weeks, 14 for baseline).
- Periods: baseline Aug 1–14; one week Aug 22–28; eight weeks Aug 22–Oct 16;
  weekly periods Aug 22 → Oct 17 in seven-day steps.

## Baseline covariate and missing indicator
- `baseline_energy_use` = baseline period total / 14 (average daily kWh).
- `baseline_imputed_indicator` = 1 if the unit's baseline endpoints covered
  < 100% of the baseline period (i.e. its baseline total required the plan's
  extrapolation/imputation), else 0. **3 units** are flagged.
  - The plan describes per-day baseline imputation and per-day missing flags, but
    then uses a *single* "indicator for missing baseline energy use" in the model.
    Taking the per-day flag literally would classify all 196 units as missing
    (every unit has at least one invalid baseline interval), producing a constant
    and uninformative covariate. I therefore flag units whose baseline *period
    total* had to be imputed, which is the quantity the model actually adjusts
    for. This is a discretionary reconciliation of the plan's two statements.
- **Imputation source (discretionary).** The plan imputes from "same size in the
  same building (or development)". No `building` field exists; `development` is
  the available geography. With the cumulative-endpoint method no interior
  imputation was needed, so this only affects the 3 extrapolated units.

## Statistical model
- Explicit plan model: `Y_ib = b0 + b1*T_ib + pi'Z_ib + alpha_b + e_ib`, with
  `T` = `treatment`, `Z` = {baseline average daily use, missing-baseline
  indicator}, `alpha_b` = block fixed effects.
- **HC2 heteroskedasticity-robust standard errors** (explicit plan requirement).
  Note: `analysis_spec.json` says `vcov_type: nonrobust`; that is an extractor
  default and is overridden by the plan's explicit HC2 requirement.
- **Block fixed effects (discretionary reconciliation).** The plan defines blocks
  as "development by bedroom size group by missing baseline energy use." Adding
  the missing dimension yields three singleton sub-blocks (the imputed units are
  isolated), which is rank-deficient. I use the randomization blocks —
  `development x bedroom_block` (27 non-singleton cells) — and include
  `baseline_imputed_indicator` as a covariate, which preserves the plan's intent
  (adjust for randomization strata and for missing-baseline status) while keeping
  the design full-rank and HC2 well-defined.
- Bedroom blocks (plan Table 2): `EF/02/03`→1, `04`→2, `05`→3, `06/07`→4.
- Blocks are encoded as a single factor `development_bedroomblock` rather than an
  explicit `C(development):C(bedroom_block)` interaction, because patsy creates an
  all-zero column for the empty `dev7 x block3` cell, which rank-deficits the design
  and corrupts the HC2 covariance. The combined factor uses only observed blocks.
- `treatment` is used as-is (0/1 indicator); its coefficient is the ITT effect.
- Inference: two-tailed, no multiple-comparison adjustment (per plan). Reported
  p-values come from the HC2 t-distribution with `df = n - k`.

## Estimands reported
1. `average_daily_energy_use_one_week` — primary RQ1 (Aug 22–28).
2. `average_daily_energy_use_eight_week` — primary RQ2 (Aug 22–Oct 16).
3. `average_daily_energy_use_week_02` … `_week_08` — secondary "by week"
   outcomes (weeks 2–8) addressing the plan's exploratory attenuation-over-time
   analysis. Week 1 equals the primary one-week estimand and is not duplicated.

**Not estimable / not reported.** The plan's secondary outcome "past the eight
week outcome period" cannot be computed: the data end Oct 16 2018, exactly at the
close of the eight-week period. It is documented here rather than emitted as a
result object with null fields (to keep `results.json` numeric and schema-clean).

## Key results (kWh/day, HC2)
| Outcome | ITT estimate | SE | 95% CI | n |
|---|---|---|---|---|
| One week (Aug 22–28) | -4.234 | 0.101 | [-4.432, -4.035] | 195 |
| Eight weeks (Aug 22–Oct 16) | -4.105 | 0.097 | [-4.294, -3.915] | 195 |
| Weekly (weeks 2–8) | -4.04 … -4.15 | 0.10–0.12 | all < 0 | 195 |

Negative estimates indicate lower average daily energy use among letter
recipients. The effect in this delivered dataset is large relative to the plan's
~2.5% cost-effectiveness benchmark, but no plan-stated assumption is contradicted.
