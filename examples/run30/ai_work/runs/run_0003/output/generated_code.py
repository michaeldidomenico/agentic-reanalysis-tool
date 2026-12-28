#!/usr/bin/env python3
"""
Independent reanalysis -- OES Project 1808
"Using social norms to decrease energy use in public housing"

Run: run_0003

Primary estimands (plan, Statistical Models):
  RQ1: ITT effect of feedback letters on average daily energy use during the
       one-week outcome period (Aug 22 - Aug 28, 2018).
  RQ2: ITT effect ... during the eight-week outcome period (Aug 22 - Oct 16, 2018).

Secondary estimands: weekly average daily energy use during each of the eight
weeks of the outcome window (plan, "Secondary outcomes ... by week").

Method (see work/DECISIONS.md for full justification):
  - Energy is measured by cumulative kWh WEM readings at 15-min intervals.
  - Invalid sensor readings (is_valid == 0) are treated as missing.
  - Period energy uses the plan's endpoint rule:
        t0* = first valid reading at/after period start
        t1* = last  valid reading at/before period end
        Y*  = kwh(t1*) - kwh(t0*),   T* = t1* - t0*
        average daily energy use = Y* * 1440 / T*_minutes
  - Analytic sample excludes units with T*/T < 0.75 (plan, missing data).
  - OLS with HC2 heteroskedasticity-robust SEs (plan, explicit).
  - Covariates: baseline average daily energy use + missing-baseline indicator.
  - Block fixed effects: development x bedroom block (randomization strata).
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))      # .../run_0003/output
RUN = os.path.dirname(HERE)                            # .../run_0003
RAW = os.path.join(RUN, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(HERE, "results.json")

MIN_OBSERVED_FRAC = 0.75   # plan: exclude units missing >75% of the period

# --------------------------------------------------------------------------
# Load + prepare
# --------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str}, parse_dates=["reading_datetime"])

# Bedroom blocks -- plan Table 2
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
df["bedroom_block"] = df["bedrooms"].map(BEDROOM_BLOCK)
assert df["bedroom_block"].notna().all(), "Unmapped bedroom code"

# Plan: exclude malfunctioning-sensor records; treated identically to missing.
valid = df[df["is_valid"] == 1].copy()
valid = valid.sort_values(["apartment_id", "reading_datetime"])

# --------------------------------------------------------------------------
# Endpoint energy-use calculation (plan transformation)
# --------------------------------------------------------------------------
def period_energy(dfv, t0, t1):
    sub = dfv[(dfv["reading_datetime"] >= t0) & (dfv["reading_datetime"] <= t1)]
    g = sub.groupby("apartment_id")
    first = g.first()
    last = g.last()
    out = pd.DataFrame({
        "t0_star": first["reading_datetime"],
        "t1_star": last["reading_datetime"],
        "c0": first["cumulative_kwh"],
        "c1": last["cumulative_kwh"],
    })
    out["T_star_min"] = (out["t1_star"] - out["t0_star"]).dt.total_seconds() / 60.0
    T_min = (t1 - t0).total_seconds() / 60.0
    out["T_min"] = T_min
    out["Y_star"] = out["c1"] - out["c0"]
    out["avg_daily"] = out["Y_star"] * 1440.0 / out["T_star_min"]
    out["observed_frac"] = out["T_star_min"] / T_min
    return out


BASELINE = (pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00"))
periods = {
    "baseline":   BASELINE,
    "one_week":   (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00")),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00")),
}
for k in range(1, 9):
    s = pd.Timestamp("2018-08-22 00:00") + pd.Timedelta(days=7 * (k - 1))
    periods["week%d" % k] = (s, s + pd.Timedelta(days=7))

res = {name: period_energy(valid, t0, t1) for name, (t0, t1) in periods.items()}

# --------------------------------------------------------------------------
# Unit-level analysis frame
# --------------------------------------------------------------------------
units = (df.drop_duplicates("apartment_id")
           [["apartment_id", "development", "bedroom_block", "treatment"]]
           .set_index("apartment_id"))

base = res["baseline"]
units["baseline_avg_daily"] = base["avg_daily"]
# Missing-baseline indicator: unit whose baseline endpoints had to be extrapolated
# (t0*/t1* not exactly on the boundary) -- i.e. baseline data were not complete.
units["missing_baseline"] = (base["observed_frac"] < 1.0).astype(int)

# --------------------------------------------------------------------------
# Model fitting
# --------------------------------------------------------------------------
# Block fixed effects: randomization strata = development x bedroom block.
# Encoded as one categorical to avoid a rank-deficient phantom empty-cell
# column when a singleton cell is dropped.
FORMULA = ("y ~ treatment + baseline_avg_daily + missing_baseline + C(block)")


def fit_outcome(period_name, label, estimand, notes):
    obs = res[period_name]
    d = units.join(obs[["avg_daily", "observed_frac"]]
                   .rename(columns={"avg_daily": "y"}))

    n_before = d.shape[0]
    # Plan exclusion: too little observed outcome data
    d = d[d["observed_frac"] >= MIN_OBSERVED_FRAC].copy()
    n_after_completeness = d.shape[0]
    # Required covariate must exist
    d = d.dropna(subset=["y", "baseline_avg_daily", "treatment"])
    # Drop singleton development x bedroom cells (no within-cell variation,
    # would give leverage-1 observations and undefined HC2 weights)
    d["block"] = (d["development"].astype(str) + "_"
                  + d["bedroom_block"].astype(str))
    cell_n = d.groupby("block")["y"].transform("size")
    n_singleton = int((cell_n < 2).sum())
    d = d[cell_n >= 2].copy()

    assert d["treatment"].nunique() == 2, "Treatment collapsed to one level"

    model = smf.ols(FORMULA, data=d).fit(cov_type="HC2")
    beta = model.params["treatment"]
    se = model.bse["treatment"]
    pval = model.pvalues["treatment"]
    ci = model.conf_int().loc["treatment"]

    r2 = model.rsquared
    summary = (
        "OLS: %s ~ treatment + baseline_avg_daily + missing_baseline "
        "+ C(block=development x bedroom_block); HC2 robust SE; n=%d; R2=%.4f"
        % ("avg_daily_energy_use", d.shape[0], r2)
    )

    decision_notes = (
        notes
        + " Units excluded for <75%% observed outcome window: %d."
          % (n_before - n_after_completeness)
        + " Singleton block cells dropped: %d observation(s)." % n_singleton
        + " Missing-baseline indicator = variables flagged in baseline endpoint"
          " extrapolation (%d unit(s) = 1)." % int(d["missing_baseline"].sum())
    )

    return {
        "outcome": "average_daily_energy_use_kwh",
        "estimate": float(beta),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(d.shape[0]),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": summary,
        "estimand": estimand,
        "decision_notes": decision_notes,
    }


results = []

results.append(fit_outcome(
    "one_week",
    "one_week",
    "ITT effect of energy-feedback letters on average daily energy use, "
    "one week after expected receipt (Aug 22-28, 2018).",
    "Primary RQ1. Baseline covariate = Aug 1-14 average daily use."))

results.append(fit_outcome(
    "eight_week",
    "eight_week",
    "ITT effect of energy-feedback letters on average daily energy use, "
    "eight weeks after expected receipt (Aug 22 - Oct 16, 2018).",
    "Primary RQ2. Baseline covariate = Aug 1-14 average daily use."))

for k in range(1, 9):
    results.append(fit_outcome(
        "week%d" % k,
        "week%d" % k,
        "Secondary: ITT effect on average daily energy use during outcome "
        "week %d (7-day window starting Aug 22, 2018)." % k,
        "Secondary by-week estimand."))

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print("Wrote %d result objects to %s" % (len(results), OUT))
for r in results:
    print("  %-42s beta=%8.4f  se=%6.4f  p=%.4f  n=%d  CI=[%.3f, %.3f]"
          % (r["estimand"][:42], r["estimate"], r["standard_error"],
             r["p_value"], r["n_analytic"],
             r["confidence_interval"][0], r["confidence_interval"][1]))
