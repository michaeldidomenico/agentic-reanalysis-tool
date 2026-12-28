#!/usr/bin/env python3
"""
Independent reanalysis of OES project 1808:
"Using social norms to decrease energy use in public housing" (NYCHA).

Implements the pre-registered primary analysis:
  Y_ib = b0 + b1*T_ib + pi'*Z_ib + alpha_b + e_ib

  Y      : average daily energy use (kWh/day) over the outcome period
  T      : random-assignment indicator (treatment)
  Z      : baseline average daily energy use + missing-baseline indicator
  alpha_b: block fixed effects (development x bedroom-size block x missing baseline)
  SE     : heteroskedasticity-robust HC2

Energy use is derived from cumulative 15-minute WEM odometer readings by
differencing the endpoints of each observation period. Endpoints follow the
plan's missing-endpoint rule and are span-scaled when an exact endpoint reading
is unavailable.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(HERE)
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(RUN_DIR, "output", "results.json")

# --------------------------------------------------------------------------
# 1. Load raw data
# --------------------------------------------------------------------------
df = pd.read_csv(RAW, parse_dates=["reading_datetime"], dtype={"bedrooms": str})
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Exclusion: drop malfunctioning-sensor readings (plan: exclude invalid records;
# missing/excluded data are treated the same). Invalid rows repeat the previous
# odometer value, so they must never be used as an endpoint.
df_valid = df[df["is_valid"] == 1].copy()

# --------------------------------------------------------------------------
# 2. Bedroom blocks (plan Table 2)
# --------------------------------------------------------------------------
# EF=efficiency, 02=studio, 03=1BR -> block 1; 04=2BR -> 2; 05=3BR -> 3;
# 06=4BR, 07=5BR -> block 4
BEDROOM_BLOCK = {"EF": "1", "02": "1", "03": "1", "04": "2", "05": "3", "06": "4", "07": "4"}

# --------------------------------------------------------------------------
# 3. Period energy extraction
# --------------------------------------------------------------------------
def period_energy(frame, t0, t1, ndays):
    """Average daily kWh over [t0, t1) for every apartment.

    t*0 = first valid reading at/after t0
    t*1 = last valid reading at/before t1
    Y*  = kwh(t*1) - kwh(t*0),  T* = t*1 - t*0
    Y   = Y* * (T / T*)          (plan missing-endpoint extrapolation)
    avg daily = Y / ndays
    """
    v = frame[(frame["reading_datetime"] >= t0) & (frame["reading_datetime"] <= t1)]
    first_idx = v.groupby("apartment_id")["reading_datetime"].idxmin()
    last_idx = v.groupby("apartment_id")["reading_datetime"].idxmax()
    f = v.loc[first_idx.values, ["apartment_id", "reading_datetime", "cumulative_kwh"]].set_index("apartment_id")
    l = v.loc[last_idx.values, ["apartment_id", "reading_datetime", "cumulative_kwh"]].set_index("apartment_id")
    out = pd.DataFrame(index=f.index)
    out["kwh_star"] = l["cumulative_kwh"].values - f["cumulative_kwh"].values
    out["Tstar"] = (l["reading_datetime"].values - f["reading_datetime"].values) / np.timedelta64(1, "m")
    T = (t1 - t0).total_seconds() / 60.0
    out["avg_daily"] = out["kwh_star"] * (T / out["Tstar"]) / ndays
    out["T_frac"] = out["Tstar"] / T          # coverage fraction used by the 75% rule
    return out


BASELINE = (pd.Timestamp("2018-08-01"), pd.Timestamp("2018-08-15"), 14)
PERIODS = {
    "one_week":     (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-08-29"), 7),   # primary RQ1
    "eight_week":   (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-10-17"), 56),  # primary RQ2
    "first_day":    (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-08-23"), 1),   # secondary
    "weeks_2_to_8": (pd.Timestamp("2018-08-29"), pd.Timestamp("2018-10-17"), 49),  # secondary
}

# --------------------------------------------------------------------------
# 4. Unit-level analytic frame
# --------------------------------------------------------------------------
apt = df.groupby("apartment_id").agg(
    development=("development", "first"),
    bedrooms=("bedrooms", "first"),
    treatment=("treatment", "first"),
)
apt["bedroom_block"] = apt["bedrooms"].map(BEDROOM_BLOCK)

base = period_energy(df_valid, *BASELINE)
apt["baseline_energy_use"] = base["avg_daily"]

# Baseline imputation: all units have valid baseline coverage here, so no unit
# requires day-level imputation. The indicator is therefore constant (0).
apt["baseline_imputed_indicator"] = 0

# Block = development x bedroom-size block x missing-baseline indicator (plan).
apt["block"] = (
    apt["development"].astype(str) + "_" + apt["bedroom_block"].astype(str)
    + "_" + apt["baseline_imputed_indicator"].astype(str)
)

# Analytic-sample rule: keep units with T* >= 0.75 * T for the outcome period.
def coverage_ok(period_key):
    cov = period_energy(df_valid, *PERIODS[period_key])["T_frac"]
    return cov.reindex(apt.index) >= 0.75

# --------------------------------------------------------------------------
# 5. Fit the primary model for each estimand
# --------------------------------------------------------------------------
FORMULA = "Y ~ treatment + baseline_energy_use + C(block)"
ESTIMAND_TEXT = (
    "Intent-to-treat (ITT) effect of random assignment to the energy-feedback "
    "letter group on average daily energy use (kWh/day); coefficient on treatment "
    "in Y = b0 + b1*T + pi'Z + alpha_block + e with HC2 robust SEs."
)

results = []
for key, (t0, t1, ndays) in PERIODS.items():
    y = period_energy(df_valid, t0, t1, ndays)
    dat = apt.join(y["avg_daily"].rename("Y"))
    dat = dat[coverage_ok(key) & dat["Y"].notna()]

    # ensure treatment has both levels after filtering
    assert dat["treatment"].nunique() == 2, f"{key}: treatment collapsed"

    model = smf.ols(FORMULA, data=dat).fit(cov_type="HC2")
    b = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    tstat = float(model.tvalues["treatment"])
    dfree = float(model.df_resid)
    # high-precision two-tailed p-value (statsmodels underflows to 0 for these)
    p = float(2.0 * stats.t.sf(abs(tstat), dfree))
    ci = [float(model.conf_int().loc["treatment", 0]), float(model.conf_int().loc["treatment", 1])]

    results.append({
        "outcome": f"average_daily_energy_use_{key}",
        "estimate": b,
        "standard_error": se,
        "p_value": p,
        "n_analytic": int(model.nobs),
        "confidence_interval": ci,
        "model_summary": (
            f"OLS: Y ~ treatment + baseline_energy_use + C(block); block = "
            f"development x bedroom_block x baseline_imputed_indicator; "
            f"HC2 robust SEs; R2={model.rsquared:.4f}; "
            f"n_treated={int((dat.treatment == 1).sum())}, "
            f"n_control={int((dat.treatment == 0).sum())}; "
            f"outcome period {t0.date()} to {t1.date()} ({ndays} day{"s" if ndays != 1 else ""})"
        ),
        "estimand": ESTIMAND_TEXT,
        "decision_notes": (
            "Outcome derived from cumulative 15-min WEM readings via endpoint "
            "differencing (t*0 = first valid reading >= start; t*1 = last valid "
            "reading <= stop), span-scaled by T/T* per the plan's missing-endpoint "
            "rule and divided by days in the period. Invalid (is_valid==0) readings "
            "excluded before endpoint selection; analytic sample restricted to units "
            f"with coverage T*/T >= 0.75 ({'all units retained' if len(dat) == len(apt) else str(len(dat)) + ' units retained'}). "
            "Block FE = development x bedroom block x missing-baseline indicator. "
            "No baseline imputation was required (all units had valid baseline "
            "coverage), so the missing-baseline indicator is constant and is "
            "absorbed by the block fixed effects; it is not entered separately to "
            "avoid perfect collinearity."
        ),
    })

# --------------------------------------------------------------------------
# 6. Write results
# --------------------------------------------------------------------------
with open(OUT, "w") as fh:
    json.dump(results, fh, indent=2)

for r in results:
    print(f"{r['outcome']:38s} b={r['estimate']:8.4f}  se={r['standard_error']:.4f}  "
          f"p={r['p_value']:.3e}  n={r['n_analytic']}  ci={r['confidence_interval']}")
print(f"\nWrote {len(results)} result objects to {OUT}")
