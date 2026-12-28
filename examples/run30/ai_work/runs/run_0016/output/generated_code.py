#!/usr/bin/env python3
"""
Per-run reanalysis of Project 1808 (NYCHA energy-feedback letters).

Implements the planned primary ITT model from plan_text.md:

    Y_ib = b0 + b1 * T_ib + pi' * Z_ib + alpha_b + e_ib

  Y_ib      = average daily energy use (kWh/day) over the outcome period
  T_ib      = `treatment` (random assignment to the letter group)
  Z_ib      = baseline average daily energy use + missing-baseline indicator
  alpha_b   = block fixed effects (development x bedroom size group)
  SEs       = heteroskedasticity-robust HC2

Energy is derived from the cumulative 15-minute WEM readings:

    Y_period = [cum(t1*) - cum(t0*)] * (T / T*)

where t0*/t1* are the first/last VALID readings inside the period and the
scale factor T/T* implements the plan's endpoint extrapolation.  The period
total is then divided by the number of days to give average daily energy use.

Only real columns are used: apartment_id, development, bedrooms, treatment,
reading_datetime, cumulative_kwh, is_valid.  Derived variables:
baseline_avg, baseline_missing, bedroom_block, one_week, eight_week, week_1..8.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

RUN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT_PATH = os.path.join(RUN_DIR, "output", "results.json")

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, dtype={"bedrooms": str})
df["rd"] = pd.to_datetime(df["reading_datetime"], format="%Y-%m-%d %H:%M:%S")

units = (
    df.groupby("apartment_id", as_index=False)
    .agg(
        development=("development", "first"),
        bedrooms=("bedrooms", "first"),
        treatment=("treatment", "first"),
    )
    .sort_values("apartment_id")
    .reset_index(drop=True)
)

# Bedroom blocks (plan Table 2): EF/02/03 -> 1; 04 -> 2; 05 -> 3; 06/07 -> 4.
BED_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
units["bedroom_block"] = units["bedrooms"].map(BED_BLOCK).astype(int)

# Wide matrices: cumulative odometer reading and validity flag by (unit, time).
cum = df.pivot(index="apartment_id", columns="rd", values="cumulative_kwh").sort_index()
val = df.pivot(index="apartment_id", columns="rd", values="is_valid").sort_index()
cum = cum.loc[units["apartment_id"].values]
val = val.loc[units["apartment_id"].values]
cols = np.array(cum.columns)
cumv = cum.values.astype(float)
valv_bool = val.values.astype(int) == 1  # invalid sensor readings excluded everywhere
n_units = cumv.shape[0]

TSTAMP = np.timedelta64(1, "m")  # minutes


# ---------------------------------------------------------------------------
# 2. Period energy (with endpoint extrapolation)
# ---------------------------------------------------------------------------
def period_energy(t0, t1):
    """Return extrapolated kWh for [t0, t1] and the availability fraction T*/T."""
    i0 = np.searchsorted(cols, np.datetime64(t0), side="left")
    i1 = np.searchsorted(cols, np.datetime64(t1), side="right")  # exclusive
    sub_val = valv_bool[:, i0:i1]
    sub_cum = cumv[:, i0:i1]
    has = sub_val.any(axis=1)

    first = np.argmax(sub_val, axis=1)
    last = sub_val.shape[1] - 1 - np.argmax(sub_val[:, ::-1], axis=1)
    rows = np.arange(n_units)
    c0, c1 = sub_cum[rows, first], sub_cum[rows, last]
    ts0, ts1 = cols[i0 + first], cols[i0 + last]

    t_star = (ts1 - ts0) / TSTAMP
    t_full = (np.datetime64(t1) - np.datetime64(t0)) / TSTAMP
    with np.errstate(invalid="ignore", divide="ignore"):
        energy = (c1 - c0) * (t_full / t_star)
        frac = t_star / t_full
    return np.where(has, energy, np.nan), np.where(has, frac, np.nan)


# ---------------------------------------------------------------------------
# 3. Baseline covariate (Aug 1 - Aug 14) with day-level imputation
# ---------------------------------------------------------------------------
BL_START = pd.Timestamp("2018-08-01 00:00:00")
BL_END = pd.Timestamp("2018-08-15 00:00:00")
boundaries = pd.date_range(BL_START, BL_END, freq="D")  # 15 midnights
bpos = {ts: int(np.searchsorted(cols, np.datetime64(ts))) for ts in boundaries}
for ts, p in bpos.items():
    assert cols[p] == np.datetime64(ts), f"baseline boundary {ts} not present"

day_cols = [f"day_{d}" for d in range(14)]
day_energy = np.full((n_units, 14), np.nan)
for d in range(14):
    p0, p1 = bpos[boundaries[d]], bpos[boundaries[d + 1]]
    good = valv_bool[:, p0] & valv_bool[:, p1]
    day_energy[good, d] = cumv[good, p1] - cumv[good, p0]

bl = pd.DataFrame(day_energy, columns=day_cols)
bl.insert(0, "apartment_id", units["apartment_id"].values)
bl = bl.merge(units[["apartment_id", "development", "bedrooms"]], on="apartment_id")
baseline_missing = bl[day_cols].isna().any(axis=1).astype(int)

# Impute a missing baseline day with the mean of same-bedroom units in the same
# development; fall back to the development mean when the cell is entirely empty.
for c in day_cols:
    cell_mean = bl.groupby(["development", "bedrooms"])[c].transform("mean")
    bl[c] = bl[c].fillna(cell_mean)
    dev_mean = bl.groupby(["development"])[c].transform("mean")
    bl[c] = bl[c].fillna(dev_mean)

units["baseline_avg"] = bl[day_cols].mean(axis=1).values
units["baseline_missing"] = baseline_missing.values
assert units["baseline_avg"].notna().all()

# ---------------------------------------------------------------------------
# 4. Outcomes: average daily energy use per period
# ---------------------------------------------------------------------------
periods = {
    "one_week": (pd.Timestamp("2018-08-22 00:00:00"), pd.Timestamp("2018-08-29 00:00:00"), 7),
    "eight_week": (pd.Timestamp("2018-08-22 00:00:00"), pd.Timestamp("2018-10-17 00:00:00"), 56),
}
for w in range(1, 9):
    t0 = pd.Timestamp("2018-08-22 00:00:00") + pd.Timedelta(days=7 * (w - 1))
    periods[f"week_{w}"] = (t0, t0 + pd.Timedelta(days=7), 7)

for name, (t0, t1, days) in periods.items():
    energy, frac = period_energy(t0, t1)
    units[name] = energy / days
    units[name + "_avail"] = frac

# Block factor: development x bedroom block (randomization blocks).
units["block"] = units["development"].astype(str) + "_" + units["bedroom_block"].astype(str)


# ---------------------------------------------------------------------------
# 5. Fit the planned OLS model with HC2 robust SEs
# ---------------------------------------------------------------------------
def fit_model(outcome, min_avail=0.75):
    """Trim the analytic sample and fit the primary model for `outcome`."""
    d = units.copy()
    # Plan: drop units with >75% missing in the outcome period of interest.
    d = d.loc[d[outcome + "_avail"] >= min_avail]
    d = d.loc[np.isfinite(d[outcome]) & np.isfinite(d["baseline_avg"])]
    d = d.loc[d["treatment"].isin([0, 1])]
    formula = f"{outcome} ~ treatment + baseline_avg + baseline_missing + C(block)"
    res = smf.ols(formula, data=d).fit(cov_type="HC2")
    return res, d, formula


def result_object(res, formula, outcome, estimand, notes):
    ci = res.conf_int().loc["treatment"]
    return {
        "outcome": outcome,
        "estimate": float(res.params["treatment"]),
        "standard_error": float(res.bse["treatment"]),
        "p_value": float(res.pvalues["treatment"]),
        "n_analytic": int(res.nobs),
        "confidence_interval": [float(ci.iloc[0]), float(ci.iloc[1])],
        "model_summary": (
            f"OLS: {formula}; vcov=HC2 (heteroskedasticity-robust); "
            f"R2={res.rsquared:.4f}, adj-R2={res.rsquared_adj:.4f}, "
            f"n_params={int(res.df_model) + 1}"
        ),
        "estimand": estimand,
        "decision_notes": notes,
    }


results = []

# --- Primary estimand 1: one-week ITT effect -------------------------------
res1, d1, f1 = fit_model("one_week")
results.append(
    result_object(
        res1, f1,
        "one_week_average_daily_energy_kwh",
        ("Primary ITT effect of random assignment to the energy-feedback letter "
         "group on average daily energy use (kWh/day) during the one-week outcome "
         "period, Aug 22-28, 2018 (t0=Aug 22 00:00, t1=Aug 29 00:00)."),
        ("Primary research question 1. Outcome = (cum(t1*)-cum(t0*))*(7d/T*)/7 "
         "from cumulative_kwh (is_valid==0 readings excluded). Analytic sample "
         "= units with T*/T >= 0.75. Covariates: baseline_avg (implied "
         "baseline_energy_use) and baseline_missing (baseline_imputed_"
         "indicator); block FE = development x bedroom_block. HC2 SEs. "
         "Non-personalized-letter exclusion not identifiable in the raw data "
         "(no letter-type field) and therefore not applied -- see DECISIONS.md."),
    )
)

# --- Primary estimand 2: eight-week ITT effect -----------------------------
res2, d2, f2 = fit_model("eight_week")
results.append(
    result_object(
        res2, f2,
        "eight_week_average_daily_energy_kwh",
        ("Primary ITT effect of random assignment to the energy-feedback letter "
         "group on average daily energy use (kWh/day) during the eight-week "
         "outcome period, Aug 22 - Oct 16, 2018 (t0=Aug 22 00:00, "
         "t1=Oct 17 00:00)."),
        ("Primary research question 2. Identical specification to the one-week "
         "model. Because the last observed reading is Oct 16 23:45, the endpoint "
         "t1* is that reading and the period total is rescaled by T/T* "
         "(56d / 55d23h45m). Analytic sample = units with T*/T >= 0.75."),
    )
)

# --- Secondary / exploratory: week-by-week ITT effects ---------------------
for w in range(1, 9):
    name = f"week_{w}"
    res, d, f = fit_model(name)
    t0 = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (w - 1))
    results.append(
        result_object(
            res, f,
            f"week_{w}_average_daily_energy_kwh",
            (f"Secondary/exploratory ITT effect on average daily energy use "
             f"(kWh/day) during week {w} of the outcome period "
             f"({t0.date()} + 7 days)."),
            ("Secondary outcome (plan: energy use by week; attenuation over "
             "time). Each week is fitted separately with the primary model "
             "specification. Exploratory; no multiplicity adjustment."),
        )
    )

# ---------------------------------------------------------------------------
# 6. Write results
# ---------------------------------------------------------------------------
with open(OUT_PATH, "w") as fh:
    json.dump(results, fh, indent=2)

print(f"Wrote {len(results)} result objects to {OUT_PATH}")
for r in results:
    print(
        f"  {r['outcome']:38s} est={r['estimate']:+.4f} "
        f"se={r['standard_error']:.4f} p={r['p_value']:.4g} n={r['n_analytic']}"
    )
