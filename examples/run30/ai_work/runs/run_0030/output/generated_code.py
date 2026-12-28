#!/usr/bin/env python3
"""
Per-run reanalysis -- Project 1808 "Using social norms to decrease energy use
in public housing".

Estimand: intent-to-treat (ITT) effect of being mailed energy-feedback letters
on average daily energy use, for a one-week and an eight-week outcome period
(plus per-week secondary outcomes).

Design implemented from plan_text.md:
  * Cumulative WEM readings at 15-minute intervals are differenced between the
    period endpoints to obtain period energy use.
  * t0 = first valid reading at/after 00:00 on the first day of the period;
    t1 = last valid reading at/before 00:00 on the day after the last day.
  * Units whose valid endpoints cover T* < 100% of the period are extrapolated:
    Y = Y* x (T / T*). Units covering < 75% of the period are dropped (none here).
  * Primary model:
        Y_ib = b0 + b1*T_ib + pi1*baseline_energy_use
               + pi2*baseline_imputed_indicator + block FE + e_ib
    with Heteroskedasticity-robust HC2 standard errors.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

RUN_DIR = Path(__file__).resolve().parent.parent
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = RUN_DIR / "output"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Load raw data
# ----------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str}, low_memory=False)
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
print(f"raw rows={len(df)} apartments={df['apartment_id'].nunique()} "
      f"dates {df['reading_datetime'].min()} .. {df['reading_datetime'].max()}")

# Exclusion rule (plan): drop malfunctioning-sensor records; treated as missing.
valid = df[df["is_valid"] == 1].copy()


# ----------------------------------------------------------------------------
# 2. Period energy use from cumulative readings (plan Table 1 + endpoint rule)
# ----------------------------------------------------------------------------
def period_energy(valid_readings, t0, t1):
    """Return per-apartment extrapolated total kWh and endpoint coverage."""
    t0 = pd.Timestamp(t0)
    t1 = pd.Timestamp(t1)
    period_minutes = (t1 - t0).total_seconds() / 60.0
    v = valid_readings[(valid_readings["reading_datetime"] >= t0) &
                       (valid_readings["reading_datetime"] <= t1)]
    v = v.sort_values(["apartment_id", "reading_datetime"])
    first = v.groupby("apartment_id").first()
    last = v.groupby("apartment_id").last()
    y_star = last["cumulative_kwh"] - first["cumulative_kwh"]
    t_star = (last["reading_datetime"] - first["reading_datetime"]).dt.total_seconds() / 60.0
    coverage = t_star / period_minutes
    # Extrapolate observed consumption to the full period.
    y_total = y_star * (period_minutes / t_star)
    return pd.DataFrame({"total_kwh": y_total, "coverage": coverage,
                         "t_star_min": t_star})


BASELINE = ("2018-08-01 00:00", "2018-08-15 00:00")   # 14 days
EIGHTWK = ("2018-08-22 00:00", "2018-10-17 00:00")    # 56 days
# Eight consecutive weekly periods (week 1 = the primary one-week period).
WEEK_ENDS = pd.date_range("2018-08-22", periods=9, freq="7D")
WEEKS = [(WEEK_ENDS[k].strftime("%Y-%m-%d %H:%M"),
          WEEK_ENDS[k + 1].strftime("%Y-%m-%d %H:%M")) for k in range(8)]

base = period_energy(valid, *BASELINE)
eight = period_energy(valid, *EIGHTWK)
week = {k: period_energy(valid, *wk) for k, wk in enumerate(WEEKS, start=1)}

# ----------------------------------------------------------------------------
# 3. Unit-level analytic frame
# ----------------------------------------------------------------------------
apt = df.groupby("apartment_id").agg(
    development=("development", "first"),
    bedrooms=("bedrooms", "first"),
    treatment=("treatment", "first"),
).reset_index()

# Bedroom blocks (plan Table 2): efficiency/studio/1BR=1, 2BR=2, 3BR=3, 4-5BR=4
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
apt["bedroom_block"] = apt["bedrooms"].map(BEDROOM_BLOCK)
# Randomization block = development x bedroom block (single factor so that empty
# development x bedroom cells do not create all-zero design columns).
apt["block"] = (apt["development"].astype(str) + "_" +
                apt["bedroom_block"].astype(str))

apt["baseline_energy_use"] = apt["apartment_id"].map(base["total_kwh"]) / 14.0
# Missing-baseline indicator: unit required endpoint extrapolation (baseline data
# not fully observed -> imputed).
apt["baseline_imputed_indicator"] = (
    apt["apartment_id"].map(base["coverage"]) < 1.0).astype(int)

apt["y_one_week"] = apt["apartment_id"].map(week[1]["total_kwh"]) / 7.0
apt["y_eight_week"] = apt["apartment_id"].map(eight["total_kwh"]) / 56.0
for k in range(1, 9):
    apt[f"y_week_{k}"] = apt["apartment_id"].map(week[k]["total_kwh"]) / 7.0

# Drop units that the 75%-coverage rule would exclude (none here) and singleton
# randomization blocks (leverage = 1 -> HC2 undefined; no within-block contrast).
block_n = apt.groupby("block")["treatment"].transform("size")
n_before = len(apt)
apt = apt[block_n > 1].copy()
print(f"dropped {n_before - len(apt)} unit(s) in singleton blocks; "
      f"analytic n={len(apt)}, treated={int(apt['treatment'].sum())}")

# ----------------------------------------------------------------------------
# 4. Fit primary model with HC2 robust standard errors
# ----------------------------------------------------------------------------
FORMULA = ("{y} ~ treatment + baseline_energy_use + baseline_imputed_indicator"
           " + C(block)")


def fit_itt(ycol):
    model = smf.ols(FORMULA.format(y=ycol), data=apt).fit(cov_type="HC2")
    est = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    p = float(model.pvalues["treatment"])
    lo, hi = (float(x) for x in model.conf_int().loc["treatment"])
    return {
        "estimate": est,
        "standard_error": se,
        "p_value": p,
        "confidence_interval": [lo, hi],
        "n_analytic": int(model.nobs),
        "model_summary": (f"OLS ITT; formula: {FORMULA.format(y=ycol)}; "
                          f"cov_type=HC2; n={int(model.nobs)}; "
                          f"R2={model.rsquared:.4f}; df_resid={int(model.df_resid)}"),
    }


results = []

PRIMARY_ESTIMAND = ("intent-to-treat effect of energy-feedback letters on average "
                    "daily energy use (kWh/day)")

r1 = fit_itt("y_one_week")
results.append({
    "outcome": "average_daily_energy_use_one_week",
    "estimand": PRIMARY_ESTIMAND + " during the one-week outcome period "
                "(Aug 22-28, 2018).",
    "decision_notes": ("Primary research question 1. Period total from cumulative "
                       "readings (Aug 22 00:00 to Aug 29 00:00), divided by 7 days; "
                       "invalid sensor records dropped; endpoint extrapolation when "
                       "coverage<100%; block FE = development x bedroom block; HC2 SE."),
    **r1,
})

r2 = fit_itt("y_eight_week")
results.append({
    "outcome": "average_daily_energy_use_eight_week",
    "estimand": PRIMARY_ESTIMAND + " during the eight-week outcome period "
                "(Aug 22-Oct 16, 2018).",
    "decision_notes": ("Primary research question 2. Period total from cumulative "
                       "readings (Aug 22 00:00 to Oct 17 00:00), divided by 56 days; "
                       "data end Oct 16 23:45 so endpoints are extrapolated ~0.02%; "
                       "invalid sensor records dropped; block FE = development x "
                       "bedroom block; HC2 SE."),
    **r2,
})

# Secondary: per-week ITT effects (weeks 2-8) to examine attenuation over time.
for k in range(2, 9):
    rk = fit_itt(f"y_week_{k}")
    results.append({
        "outcome": f"average_daily_energy_use_week_{k:02d}",
        "estimand": PRIMARY_ESTIMAND + f" during week {k} of the outcome period "
                    f"({WEEKS[k-1][0][:10]} to {WEEKS[k-1][1][:10]}).",
        "decision_notes": (f"Secondary/exploratory 'by week' outcome (week {k}) to "
                           "assess attenuation of the letter effect over time; same "
                           "model specification and HC2 SE as the primary analyses."),
        **rk,
    })

with open(OUT / "results.json", "w") as fh:
    json.dump(results, fh, indent=2)

print(json.dumps([{k: v for k, v in r.items() if k != "model_summary"}
                  for r in results], indent=2))
