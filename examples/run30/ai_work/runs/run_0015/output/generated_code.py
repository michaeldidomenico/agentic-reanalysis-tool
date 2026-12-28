#!/usr/bin/env python3
"""Per-run reanalysis: NYCHA energy-feedback letters (project 1808).

Primary (confirmatory) estimands, following plan_text.md:
  RQ1: ITT effect of the first feedback letter on average daily energy use in the
       one week after expected receipt (2018-08-22 .. 2018-08-28).
  RQ2: ITT effect of the four feedback letters on average daily energy use over
       eight weeks (2018-08-22 .. 2018-10-16).

Model (plan):
    Y_ib = b0 + b1 * T_ib + Z'_ib * pi + alpha_b + e_ib
    Y      = average daily energy use (kWh/day) in the outcome period
    T      = treatment indicator (mailed feedback letters)
    Z      = baseline average daily energy use + missing-baseline indicator
    alpha_b= block fixed effects (development x bedroom-size group)
    SE     = heteroskedasticity-robust HC2

Energy use is derived from cumulative 15-minute WEM readings (odometer):
    Y = kWh(t1) - kWh(t0), with t0/t1 the period endpoints; when an endpoint
    reading is invalid/missing the nearest valid reading inside the period is
    used and the period total is rescaled by T / T* (plan "Treatment of Missing
    Data").  Average daily energy use = Y* / (T* in days), so the rescaling
    cancels for the daily average.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))          # .../run_0015/output
RUN_DIR = os.path.dirname(HERE)                            # .../run_0015
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(HERE, "results.json")

# ----------------------------------------------------------------------------
# 1. Load + normalise
# ----------------------------------------------------------------------------
raw = pd.read_csv(RAW, dtype={"bedrooms": str})
raw["reading_datetime"] = pd.to_datetime(raw["reading_datetime"])

BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
raw["bedroom_block"] = raw["bedrooms"].map(BEDROOM_BLOCK)

units = (
    raw.groupby("apartment_id")
    .agg(
        development=("development", "first"),
        bedrooms=("bedrooms", "first"),
        bedroom_block=("bedroom_block", "first"),
        treatment=("treatment", "first"),
    )
    .reset_index()
)

# Invalid sensor readings are treated as missing (plan: Data Exclusion).
valid = raw[raw["is_valid"] == 1].copy()

# ----------------------------------------------------------------------------
# 2. Outcome periods: average daily energy use per unit
# ----------------------------------------------------------------------------
PERIODS = {
    "baseline":   (pd.Timestamp("2018-08-01"), pd.Timestamp("2018-08-15"), 14),
    "one_week":   (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-08-29"), 7),
    "eight_week": (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-10-17"), 56),
}


def period_energy(period):
    """Endpoint-difference energy use + observed fraction T*/T per unit."""
    start, end, days = PERIODS[period]
    win = valid[(valid["reading_datetime"] >= start) & (valid["reading_datetime"] <= end)]
    rows = []
    for aid, g in win.groupby("apartment_id"):
        g = g.sort_values("reading_datetime")
        t0, t1 = g["reading_datetime"].iloc[0], g["reading_datetime"].iloc[-1]
        y0, y1 = g["cumulative_kwh"].iloc[0], g["cumulative_kwh"].iloc[-1]
        tstar_min = (t1 - t0).total_seconds() / 60.0
        if tstar_min <= 0:
            avg, coverage = np.nan, 0.0
        else:
            avg = (y1 - y0) * 1440.0 / tstar_min      # kWh/day
            coverage = tstar_min / (days * 1440.0)     # fraction of period observed
        rows.append(
            {"apartment_id": aid, "avg_daily": avg, "coverage": coverage}
        )
    return pd.DataFrame(rows)


outcomes = {}
for p in ("one_week", "eight_week"):
    outcomes[p] = period_energy(p).rename(
        columns={"avg_daily": f"y_{p}", "coverage": f"cov_{p}"}
    )

# ----------------------------------------------------------------------------
# 3. Baseline average daily energy use with day-level imputation
#    (plan: impute missing baseline days with the mean of same-size units in the
#     same building/development that have valid data that day; flag imputation.)
# ----------------------------------------------------------------------------
days = list(pd.date_range("2018-08-01", "2018-08-14", freq="D"))

mid = valid[(valid["reading_datetime"].dt.hour == 0) & (valid["reading_datetime"].dt.minute == 0)]
mid_series = mid.set_index(["apartment_id", "reading_datetime"])["cumulative_kwh"]

daily = []
for aid in units["apartment_id"]:
    for d in days:
        a = mid_series.get((aid, d), np.nan)
        b = mid_series.get((aid, d + pd.Timedelta(days=1)), np.nan)
        val = b - a if (pd.notna(a) and pd.notna(b)) else np.nan
        daily.append({"apartment_id": aid, "day": d, "day_kwh": val})
daily = pd.DataFrame(daily)

daily = daily.merge(
    units[["apartment_id", "development", "bedroom_block"]], on="apartment_id", how="left"
)
daily["day_missing"] = daily["day_kwh"].isna()

# same-size / same-development daily mean from valid units
peer_mean = (
    daily[~daily["day_missing"]]
    .groupby(["development", "bedroom_block", "day"])["day_kwh"]
    .mean()
    .rename("peer_mean")
)
daily = daily.merge(peer_mean, on=["development", "bedroom_block", "day"], how="left")
daily["day_kwh_imp"] = daily["day_kwh"].fillna(daily["peer_mean"])

base = (
    daily.groupby("apartment_id")
    .agg(
        baseline_energy_use=("day_kwh_imp", "mean"),
        baseline_imputed_indicator=("day_missing", "max"),
    )
    .reset_index()
)
base["baseline_imputed_indicator"] = base["baseline_imputed_indicator"].astype(int)

# ----------------------------------------------------------------------------
# 4. Assemble analytic frame
# ----------------------------------------------------------------------------
frame = units.merge(base, on="apartment_id", how="left")
for p in ("one_week", "eight_week"):
    frame = frame.merge(outcomes[p], on="apartment_id", how="left")

frame["block"] = frame["development"].astype(str) + "_" + frame["bedroom_block"].astype(str)

FORMULA = (
    "y ~ treatment + baseline_energy_use + baseline_imputed_indicator + C(block)"
)


def fit_period(period, ycol, covcol, min_coverage=0.75):
    d_all = frame.dropna(subset=[ycol, "baseline_energy_use"]).copy()
    n_before = int(len(d_all))
    d = d_all[d_all[covcol] >= min_coverage].copy()  # plan 75%-observed rule
    d = d[d["treatment"].isin([0, 1])]
    n_dropped_coverage = n_before - int(len(d))
    d["y"] = d[ycol]
    model = smf.ols(FORMULA, data=d).fit(cov_type="HC2")
    ci = model.conf_int().loc["treatment"]
    ctrl_mean = float(d.loc[d.treatment == 0, "y"].mean())
    return {
        "outcome": f"average_daily_energy_use_{period}",
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(model.pvalues["treatment"]),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": {
            "formula": FORMULA,
            "vcov": "HC2",
            "r_squared": float(model.rsquared),
            "treatment_mean_kwh_per_day": float(d.loc[d.treatment == 1, "y"].mean()),
            "control_mean_kwh_per_day": float(d.loc[d.treatment == 0, "y"].mean()),
            "n_treated": int((d.treatment == 1).sum()),
            "n_control": int((d.treatment == 0).sum()),
            "n_blocks": int(d["block"].nunique()),
            "effect_pct_of_control_mean": float(
                100.0 * model.params["treatment"] / ctrl_mean
            ),
            "n_dropped_lt75pct_coverage": int(n_dropped_coverage),
            "baseline_imputed_units_in_sample": int(
                d["baseline_imputed_indicator"].sum()
            ),
        },
        "estimand": (
            "ITT effect of mailed energy-feedback letter(s) on average daily "
            f"electricity use (kWh/day) during the {period.replace('_', ' ')} "
            "outcome period"
        ),
        "decision_notes": (
            "OLS with HC2 robust SEs per plan. Outcome derived from cumulative "
            "15-min WEM readings via endpoint differences with T*/T rescaling; "
            "invalid readings (is_valid==0) treated as missing. Baseline is the "
            "mean of 14 daily (midnight-to-midnight) values; missing baseline days "
            "imputed with same-development/same-bedroom-block valid-unit means and "
            "flagged. Block FE = development x bedroom-size group. Units with "
            "<75% of the outcome period observed excluded."
        ),
    }


results = [
    fit_period("one_week", "y_one_week", "cov_one_week"),
    fit_period("eight_week", "y_eight_week", "cov_eight_week"),
]

with open(OUT, "w") as fh:
    json.dump(results, fh, indent=2)

for r in results:
    print(r["outcome"], "b=", round(r["estimate"], 4),
          "se=", round(r["standard_error"], 4),
          "p=", round(r["p_value"], 4), "n=", r["n_analytic"])
