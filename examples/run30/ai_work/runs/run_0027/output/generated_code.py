#!/usr/bin/env python3
"""
Per-run reanalysis for project 1808 -- "Using social norms to decrease energy use
in public housing" (NYCHA energy-feedback letters).

This script reproduces the confirmatory intent-to-treat (ITT) analysis described in
plan_text.md using the raw 15-minute cumulative-kWh WEM readings.

Author: independent analyst (run_0027)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# --------------------------------------------------------------------------- #
# Paths (all confined to this run workspace)
# --------------------------------------------------------------------------- #
RUN_DIR = Path(__file__).resolve().parent.parent
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = RUN_DIR / "output"
OUT.mkdir(parents=True, exist_ok=True)

MIN_COVERAGE_FRAC = 0.75  # plan: keep units with T* >= 0.75 * T

# --------------------------------------------------------------------------- #
# 1. Load raw data
# --------------------------------------------------------------------------- #
raw = pd.read_csv(RAW, dtype={"bedrooms": str})
raw["reading_datetime"] = pd.to_datetime(raw["reading_datetime"])
raw = raw.sort_values(["development", "apartment_id", "reading_datetime"]).reset_index(drop=True)

# --------------------------------------------------------------------------- #
# 2. Bedroom blocks (Table 2 of the plan)
#    Block 1 = efficiency / studio / 1 bedroom; 2 = 2 bedroom;
#    3 = 3 bedroom; 4 = 4 & 5 bedroom
# --------------------------------------------------------------------------- #
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
raw["bedroom_block"] = raw["bedrooms"].map(BEDROOM_BLOCK)

# Sensor records flagged invalid are treated the same as missing data (plan).
valid = raw[raw["is_valid"] == 1].copy()

# --------------------------------------------------------------------------- #
# 3. Observation periods (Table 1 of the plan)
#    t0 = 00:00 first day; t1 = 00:00 day after last day (exclusive upper bound)
# --------------------------------------------------------------------------- #
PERIODS = {
    "baseline_energy_use": ("2018-08-01", "2018-08-15"),   # Wed Aug 1 - Tue Aug 14
    "one_week": ("2018-08-22", "2018-08-29"),              # Wed Aug 22 - Tue Aug 28
    "eight_week": ("2018-08-22", "2018-10-17"),            # Wed Aug 22 - Tue Oct 16
}
# Secondary ("by week") outcome periods embedded in the eight-week window.
for wk in range(1, 9):
    start = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (wk - 1))
    end = start + pd.Timedelta(days=7)
    PERIODS[f"week{wk}"] = (str(start.date()), str(end.date()))


def period_energy(group, t0, t1):
    """Cumulative energy use over [t0, t1) for one unit using valid readings.

    t0* = first valid reading at/after t0; t1* = last valid reading strictly
    before t1.  T* = t1* - t0*; Y* = cumulative_kwh(t1*) - cumulative_kwh(t0*).
    Partial-coverage units are scaled to the full window: Y = Y* * (T / T*).
    Returns (total_kwh, Tstar_minutes, frac_coverage).
    """
    T = (t1 - t0).total_seconds() / 60.0
    g = group[(group["reading_datetime"] >= t0) & (group["reading_datetime"] < t1)]
    if len(g) == 0:
        return np.nan, np.nan, 0.0
    t0s = g["reading_datetime"].iloc[0]
    t1s = g["reading_datetime"].iloc[-1]
    tstar = (t1s - t0s).total_seconds() / 60.0
    ystar = g["cumulative_kwh"].iloc[-1] - g["cumulative_kwh"].iloc[0]
    if tstar <= 0:
        return np.nan, np.nan, 0.0
    y_total = ystar * (T / tstar)
    return y_total, tstar, tstar / T


# Build one row per unit.
records = []
for (dev, apt), grp in valid.groupby(["development", "apartment_id"], sort=True):
    row = {"development": dev, "apartment_id": apt}
    for name, (a, b) in PERIODS.items():
        t0, t1 = pd.Timestamp(a), pd.Timestamp(b)
        days = (t1 - t0).days
        ytot, tstar, frac = period_energy(grp, t0, t1)
        row[f"{name}_avg"] = ytot / days if np.isfinite(ytot) else np.nan
        row[f"{name}_frac"] = frac
        row[f"{name}_days"] = days
    records.append(row)

unit = pd.DataFrame.from_records(records)

# Static unit attributes (constant within unit).
attrs = valid.groupby(["development", "apartment_id"], as_index=False).agg(
    treatment=("treatment", "first"),
    bedrooms=("bedrooms", "first"),
    bedroom_block=("bedroom_block", "first"),
)
unit = unit.merge(attrs, on=["development", "apartment_id"], how="left")

# --------------------------------------------------------------------------- #
# 4. Baseline imputation indicator
#    A baseline day is "missing" for a unit when it contains no valid reading.
#    (No such unit-days exist here; the indicator is therefore identically 0,
#     which we verify and record.)
# --------------------------------------------------------------------------- #
bl = valid[
    (valid["reading_datetime"] >= pd.Timestamp("2018-08-01"))
    & (valid["reading_datetime"] < pd.Timestamp("2018-08-15"))
].copy()
bl["day"] = bl["reading_datetime"].dt.floor("D")
day_present = bl.groupby(["development", "apartment_id", "day"]).size().unstack(fill_value=0)
any_missing_day = (day_present == 0).any(axis=1).rename("baseline_imputed_indicator")
unit = unit.merge(any_missing_day, on=["development", "apartment_id"], how="left")
unit["baseline_imputed_indicator"] = unit["baseline_imputed_indicator"].fillna(False).astype(int)

# --------------------------------------------------------------------------- #
# 5. Analytic-sample construction
#    - Coverage rule: keep units with >= 75% coverage of the outcome window.
#    - Units sent non-personalized letters: this information is NOT present in
#      the raw data, so that exclusion cannot be implemented (see DECISIONS.md).
# --------------------------------------------------------------------------- #
def analytic_sample(df, period):
    return df[df[f"{period}_frac"] >= MIN_COVERAGE_FRAC].copy()


# --------------------------------------------------------------------------- #
# 6. Model fitting
#    Y = b0 + b1*treatment + baseline_energy_use (+ baseline_imputed_indicator)
#        + block fixed effects (development x bedroom_block) + e,  HC2 SEs
# --------------------------------------------------------------------------- #
unit["baseline_energy_use"] = unit["baseline_energy_use_avg"]  # plan/spec covariate name
has_imputed_variation = unit["baseline_imputed_indicator"].nunique() > 1

COV = ["baseline_energy_use"]
if has_imputed_variation:
    COV.append("baseline_imputed_indicator")

FORMULA = (
    "outcome ~ treatment + " + " + ".join(COV) + " + C(development) * C(bedroom_block)"
)


def fit_model(data, period):
    d = analytic_sample(data, period).copy()
    d["outcome"] = d[f"{period}_avg"]
    model = smf.ols(FORMULA, data=d).fit(cov_type="HC2")
    ci = model.conf_int().loc["treatment"]
    summary = {
        "formula": FORMULA,
        "vcov_type": "HC2",
        "n_obs": int(model.nobs),
        "n_params": len(model.params),
        "r_squared": round(float(model.rsquared), 6),
        "adj_r_squared": round(float(model.rsquared_adj), 6),
        "block_definition": "development x bedroom_block (interaction fixed effects)",
        "covariates": COV,
        "outcome_period": period,
        "outcome_units": "average kWh per day",
    }
    return {
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(model.pvalues["treatment"]),
        "confidence_interval": [float(ci.iloc[0]), float(ci.iloc[1])],
        "n_analytic": int(model.nobs),
        "model_summary": summary,
        "tstat": float(model.tvalues["treatment"]),
    }


def build(label, outcome_desc, period, notes):
    fit = fit_model(unit, period)
    return {
        "outcome": outcome_desc,
        "estimate": fit["estimate"],
        "standard_error": fit["standard_error"],
        "p_value": fit["p_value"],
        "n_analytic": fit["n_analytic"],
        "confidence_interval": fit["confidence_interval"],
        "model_summary": fit["model_summary"],
        "estimand": label,
        "decision_notes": notes,
    }


results = []

# ---- Primary estimands ---------------------------------------------------- #
results.append(build(
    "ITT effect of first feedback letter on average daily energy use in the week "
    "after expected receipt (Aug 22-28, 2018)",
    "average_daily_energy_use_one_week",
    "one_week",
    "Primary outcome 1. Analytic sample = units with >=75% valid 15-min coverage of "
    "the one-week window (all 196 units qualify). Invalid sensor rows (is_valid==0) "
    "treated as missing. Cumulative-kWh endpoints taken at the first valid reading "
    "at/after 00:00 Aug 22 and last valid reading before 00:00 Aug 29; partial "
    "coverage scaled by T/T*. Baseline covariate = average daily kWh Aug 1-14. "
    "Block FE = development x bedroom_block interaction. HC2 heteroskedasticity-robust "
    "SEs per plan. No multiple-comparison adjustment (plan states none needed).",
))

results.append(build(
    "ITT effect of four feedback letters on average daily energy use over eight "
    "weeks after expected receipt (Aug 22 - Oct 16, 2018)",
    "average_daily_energy_use_eight_week",
    "eight_week",
    "Primary outcome 2. Same specification as primary outcome 1, with the eight-week "
    "window. Analytic sample = units with >=75% coverage of the eight-week window "
    "(all 196 units qualify). Baseline covariate and block FE identical across the "
    "two primary models.",
))

# ---- Secondary estimand: week-by-week attenuation ------------------------- #
for wk in range(1, 9):
    start = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (wk - 1))
    end = start + pd.Timedelta(days=7)
    results.append(build(
        f"Exploratory ITT effect on average daily energy use in outcome week {wk} "
        f"({start.date()} to {(end - pd.Timedelta(days=1)).date()})",
        f"average_daily_energy_use_week{wk}",
        f"week{wk}",
        "Secondary/exploratory 'by week' analysis explicitly anticipated by the plan "
        "(attenuation of effects over time). Same model specification, covariates, "
        "block FE and HC2 SEs as the primary models. These are exploratory and are "
        "not adjusted for multiple comparisons.",
    ))

# ---- Secondary estimand: post-eight-week period --------------------------- #
results.append({
    "outcome": "average_daily_energy_use_post_eight_week",
    "estimate": None,
    "standard_error": None,
    "p_value": None,
    "n_analytic": 0,
    "confidence_interval": None,
    "model_summary": {
        "formula": None,
        "vcov_type": None,
        "n_obs": 0,
        "note": "NOT ESTIMATED -- raw data end 2018-10-16 23:45; no observations "
                "exist after the eight-week outcome window.",
    },
    "estimand": "ITT effect on average daily energy use past the eight-week outcome "
                "period",
    "decision_notes": "The plan lists energy use past the eight-week period as a "
                      "secondary outcome, but the supplied raw data terminate on "
                      "2018-10-16 23:45, i.e. the final day of the eight-week window. "
                      "No post-period measurements are available, so this estimand "
                      "is not estimable and is reported as null rather than "
                      "fabricated.",
})

# --------------------------------------------------------------------------- #
# 7. Write results
# --------------------------------------------------------------------------- #
(OUT / "results.json").write_text(json.dumps(results, indent=2))
print(f"Wrote {len(results)} result objects to {OUT / 'results.json'}")
for r in results:
    est = r["estimate"]
    if est is None:
        print(f"  {r['outcome']:<42s}  NOT ESTIMABLE")
    else:
        print(
            f"  {r['outcome']:<42s}  est={est: .4f}  se={r['standard_error']:.4f}  "
            f"p={r['p_value']:.4f}  n={r['n_analytic']}"
        )
