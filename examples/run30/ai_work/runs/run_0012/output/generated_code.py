#!/usr/bin/env python3
"""
Independent reanalysis -- NYCHA / OES project 1808
"Using social norms to decrease energy use in public housing"

Run: run_0012

Implements the confirmatory plan in plan_text.md:
  * 15-minute cumulative (odometer) WEM readings -> energy use by subtraction.
  * Primary outcomes: average DAILY energy use for (a) one week and (b) eight
    weeks after expected receipt of the first letter.
  * Baseline covariate: average daily energy use Aug 1 - Aug 14.
  * Model: OLS of avg daily outcome on treatment + baseline energy +
    imputed-baseline indicator + block (development x bedroom-group) fixed
    effects, with HC2 heteroskedasticity-robust standard errors.

Every methodological choice not fixed by the plan is documented in
work/DECISIONS.md and in the per-result `decision_notes`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

RUN = Path(__file__).resolve().parent.parent
RAW = RUN / "input" / "raw_data" / "nycha_energy.csv"
OUT = RUN / "output"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str}, parse_dates=["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Plan: energy-use records from malfunctioning sensors are excluded and
# excluded observations are treated exactly like missing data.
df["cum"] = np.where(df["is_valid"] == 1, df["cumulative_kwh"], np.nan)

# ----------------------------------------------------------------------------
# 2. Period definitions (plan Table 1)
# ----------------------------------------------------------------------------
P1   = pd.Timestamp("2018-08-01 00:00")   # baseline start
P2   = pd.Timestamp("2018-08-15 00:00")   # baseline stop  (= day after 14 Aug)
O0   = pd.Timestamp("2018-08-22 00:00")   # outcome start (both primary periods)
O1W  = pd.Timestamp("2018-08-29 00:00")   # one-week stop
O8W  = pd.Timestamp("2018-10-17 00:00")   # eight-week stop

def bedroom_block(b: str) -> int:
    """Plan Table 2: EF/02/03 -> 1, 04 -> 2, 05 -> 3, 06/07 -> 4."""
    return {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}[b]

def endpoint_energy(g: pd.DataFrame, t0, t1):
    """Plan endpoint rule.

    t0* = first valid reading at/after 00:00 on the first day of the period.
    t1* = latest valid reading at/before 00:00 on the day after the last day.
    Returns (cum0, cum1, span_days); span is the observed length T*.
    """
    v = g.dropna(subset=["cum"])
    after = v[v["reading_datetime"] >= t0]
    before = v[v["reading_datetime"] <= t1]
    if after.empty or before.empty:
        return np.nan, np.nan, np.nan
    ts0 = after["reading_datetime"].iloc[0]
    ts1 = before["reading_datetime"].iloc[-1]
    c0 = float(after["cum"].iloc[0])
    c1 = float(before["cum"].iloc[-1])
    span = (ts1 - ts0).total_seconds() / 86400.0
    return c0, c1, span

# ----------------------------------------------------------------------------
# 3. Unit-level frame
# ----------------------------------------------------------------------------
unit = (df.groupby("apartment_id")
          .agg(development=("development", "first"),
               bedrooms=("bedrooms", "first"),
               treatment=("treatment", "first"))
          .reset_index())
unit["bed_block"] = unit["bedrooms"].map(bedroom_block)
unit["fe_block"] = unit["development"].astype(str) + "_" + unit["bed_block"].astype(str)

# --- 3a. Baseline: daily energy use Aug 1 .. Aug 14, with plan imputation ----
day_bounds = pd.date_range(P1, P2, freq="D")            # 15 midnights -> 14 days
mid = df[df["reading_datetime"].isin(day_bounds)]
cum_mid = mid.pivot_table(index="apartment_id", columns="reading_datetime",
                          values="cum", aggfunc="first")
daily = pd.DataFrame(index=cum_mid.index)
for i in range(14):
    daily[f"d{i+1}"] = cum_mid.get(day_bounds[i+1], np.nan) - cum_mid.get(day_bounds[i], np.nan)
day_cols = list(daily.columns)

# Missing-day flag (before imputation): a baseline day is missing when either of
# its two midnight boundary readings is invalid.
missing_any = daily[day_cols].isna().any(axis=1)

# Impute a missing day with the mean for same-size units in the same building
# (development), falling back to the development mean if the size cell is empty.
meta = unit.set_index("apartment_id")[["development", "bedrooms"]]
filled = daily.copy()
for col in day_cols:
    tmp = meta.copy()
    tmp["v"] = daily[col]
    size_mean = tmp.groupby(["development", "bedrooms"])["v"].transform("mean")
    dev_mean = tmp.groupby("development")["v"].transform("mean")
    fill = size_mean.fillna(dev_mean)
    miss = daily[col].isna()
    filled.loc[miss, col] = fill[miss]

baseline = pd.DataFrame({
    "apartment_id": filled.index,
    "baseline_energy_use": filled[day_cols].mean(axis=1).values,
})
baseline["baseline_imputed"] = missing_any.reindex(baseline["apartment_id"]).values.astype(int)
unit = unit.merge(baseline, on="apartment_id", how="left")

# --- 3b. Outcome periods -----------------------------------------------------
periods = {
    "one_week":   (O0,  O1W, 7),
    "eight_week": (O0,  O8W, 56),
    "first_day":  (O0,  pd.Timestamp("2018-08-23 00:00"), 1),
    "late_4wk":   (pd.Timestamp("2018-09-19 00:00"), O8W, 28),
}
for name, (t0, t1, T) in periods.items():
    rec = []
    for aid, g in df.groupby("apartment_id"):
        c0, c1, span = endpoint_energy(g, t0, t1)
        if np.isnan(span) or span <= 0:
            rec.append((aid, np.nan, np.nan))
        else:
            rec.append((aid, (c1 - c0) / span, span))     # avg daily kWh; observed span
    pr = pd.DataFrame(rec, columns=["apartment_id", f"{name}_daily", f"{name}_span"])
    unit = unit.merge(pr, on="apartment_id", how="left")

# ----------------------------------------------------------------------------
# 4. Exclusion rules
# ----------------------------------------------------------------------------
# (i) units with < 75% of the outcome period observed are excluded (per period);
# (ii) treatment must retain both levels.
def usable(period, T):
    ok = unit[f"{period}_span"] >= 0.75 * T
    ok &= unit[f"{period}_daily"].notna()
    ok &= unit["baseline_energy_use"].notna()
    sub = unit[ok].copy()
    return sub

# ----------------------------------------------------------------------------
# 5. Fit models
# ----------------------------------------------------------------------------
ESTIMANDS = [
    ("one_week_average_daily_energy_use", "one_week", 7,
     "Primary (RQ1). ITT effect of the first feedback letter on average daily "
     "energy use during the one-week outcome period (Aug 22-28, 2018)."),
    ("eight_week_average_daily_energy_use", "eight_week", 56,
     "Primary (RQ2). ITT effect of four feedback letters on average daily energy "
     "use during the eight-week outcome period (Aug 22-Oct 16, 2018)."),
    ("first_day_average_daily_energy_use", "first_day", 1,
     "Secondary (shorter period). ITT effect on energy use on the first full day "
     "after expected receipt (Aug 22)."),
    ("late_period_weeks_5_to_8_average_daily_energy_use", "late_4wk", 28,
     "Secondary / attenuation. ITT effect on average daily energy use during "
     "weeks 5-8 of the letters period (Sep 19-Oct 16, 2018)."),
]

results = []
for estimand, period, T, est_desc in ESTIMANDS:
    sub = usable(period, T)
    sub["y"] = sub[f"{period}_daily"]
    formula = ("y ~ treatment + baseline_energy_use + baseline_imputed "
               "+ C(fe_block)")
    model = smf.ols(formula, data=sub).fit(cov_type="HC2")
    ci = model.conf_int().loc["treatment"]
    summ = (f"OLS, HC2 robust SE. formula: {formula}. "
            f"n={int(model.nobs)}, R2={model.rsquared:.4f}, "
            f"n_block_levels={sub['fe_block'].nunique()}, "
            f"n_treated={int(sub['treatment'].sum())}, "
            f"n_control={int((sub['treatment'] == 0).sum())}.")
    results.append({
        "outcome": f"average daily energy use (kWh/day), {period}",
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(model.pvalues["treatment"]),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci.iloc[0]), float(ci.iloc[1])],
        "model_summary": summ,
        "estimand": estimand,
        "decision_notes": (
            est_desc + " OLS with block fixed effects (development x bedroom "
            "group) and HC2 robust SE; baseline daily energy use (Aug 1-14, "
            "day-level, imputed per plan) and an imputed-baseline indicator as "
            "covariates. Invalid (is_valid==0) readings treated as missing; "
            "endpoints selected as first valid reading >= period start and last "
            "valid reading <= period stop, with T/T* rescaling for shortfall. "
            "Units with <75% of the period observed are excluded. Non-personalized"
            "-letter exclusions could not be applied (no letter-type field)."
        ),
    })

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
