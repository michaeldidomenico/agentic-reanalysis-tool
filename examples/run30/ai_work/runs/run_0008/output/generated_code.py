"""
Per-run reanalysis: Project 1808 - "Using social norms to decrease energy use
in public housing" (NYCHA energy-feedback letters).

Independent analyst run. Implements the analysis plan (plan_text.md) on the raw
15-minute cumulative-kWh WEM readings in input/raw_data/nycha_energy.csv.

Primary estimands (plan "Statistical Models", RQ1 & RQ2):
    beta_1 = ITT effect of being mailed the energy-feedback letter(s) on average
             daily energy use during (a) the one-week outcome period and
             (b) the eight-week outcome period.

Model (plan):
    Y_ib = b0 + b1*T_ib + pi' Z_ib + alpha_b + eps_ib
      Y_ib    : average daily energy use in the outcome period
      T_ib    : random-assignment indicator for the letter group ("treatment")
      Z_ib    : baseline average daily energy use + missing-baseline indicator
      alpha_b : block fixed effects (development x bedroom group x missing baseline)
    Heteroskedasticity-robust HC2 standard errors.

Secondary (exploratory) estimands: shorter "by week" periods (weeks 1-4 and
weeks 5-8) to examine attenuation over time.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import scipy.stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(HERE)
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(HERE, "results.json")

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str})
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Cumulative kWh is a monotone odometer -> energy in an interval is a difference.
df["delta"] = df.groupby("apartment_id")["cumulative_kwh"].diff()

# Bedroom blocks (plan Table 2):
#   1 = efficiency / studio / 1-bedroom ('EF','02','03')
#   2 = 2-bedroom ('04')
#   3 = 3-bedroom ('05')
#   4 = 4- & 5-bedroom ('06','07')
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
df["bedroom_block"] = df["bedrooms"].map(BEDROOM_BLOCK).astype(int)

# ---------------------------------------------------------------------------
# 2. Observation periods (plan Table 1). t0 inclusive, t1 exclusive (00:00).
# ---------------------------------------------------------------------------
PERIODS = {
    "baseline":   (pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00"), 14),
    "one_week":   (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00"), 7),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00"), 56),
    "weeks_1_4":  (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-09-19 00:00"), 28),
    "weeks_5_8":  (pd.Timestamp("2018-09-19 00:00"), pd.Timestamp("2018-10-17 00:00"), 28),
}


def period_energy(ap, t0, t1):
    """Total kWh over (t0, t1] for one apartment, plan missing-endpoint rule.

    t0* = first valid reading at/after t0; t1* = last valid reading strictly
    before t1.  Y* = c(t1*) - c(t0*), T* = t1* - t0*, and the period total is
    Y = Y* * (T / T*) where T = t1 - t0 (plan: extrapolation for units with
    missing/excluded endpoint readings).  Returns (Y_kwh, T_star_min, T_min,
    n_valid_readings).
    """
    win = ap[(ap["reading_datetime"] >= t0) & (ap["reading_datetime"] < t1)]
    valid = win[win["is_valid"] == 1]
    T = (t1 - t0).total_seconds() / 60.0
    if len(valid) == 0:
        return np.nan, 0.0, T, 0
    t0s = valid["reading_datetime"].iloc[0]
    t1s = valid["reading_datetime"].iloc[-1]
    c0 = valid["cumulative_kwh"].iloc[0]
    c1 = valid["cumulative_kwh"].iloc[-1]
    Tstar = (t1s - t0s).total_seconds() / 60.0
    if Tstar <= 0:
        return np.nan, Tstar, T, len(valid)
    y = (c1 - c0) * (T / Tstar)
    return y, Tstar, T, len(valid)


rows = []
for ap_id, ap in df.groupby("apartment_id"):
    rec = {
        "apartment_id": ap_id,
        "development": int(ap["development"].iloc[0]),
        "bedrooms": ap["bedrooms"].iloc[0],
        "bedroom_block": int(ap["bedroom_block"].iloc[0]),
        "treatment": int(ap["treatment"].iloc[0]),
    }
    for name, (t0, t1, days) in PERIODS.items():
        y, Tstar, T, nvalid = period_energy(ap, t0, t1)
        rec[f"{name}_kwh"] = y
        rec[f"{name}_daily"] = y / days if np.isfinite(y) else np.nan
        rec[f"{name}_Tstar"] = Tstar
        rec[f"{name}_T"] = T
        rec[f"{name}_nvalid"] = nvalid
    rows.append(rec)

unit = pd.DataFrame(rows)
# Plan covariate name for baseline average daily energy use.
unit["baseline_energy_use"] = unit["baseline_daily"]

# ---------------------------------------------------------------------------
# 3. Missing-baseline indicator & imputation (plan "Treatment of Missing Data")
#    A baseline *day* is "missing" when the unit has no valid reading that day.
#    Missing daily energy would be imputed with the mean of same-size units in
#    the same building (development) and a dichotomous indicator set to 1.
#    (No such days exist in this dataset, so the indicator is constant 0.)
# ---------------------------------------------------------------------------
bwin = (df["reading_datetime"] >= PERIODS["baseline"][0]) & (
    df["reading_datetime"] < PERIODS["baseline"][1]
)
bw = df[bwin].copy()
bw["bdate"] = bw["reading_datetime"].dt.date
day_valid = bw.groupby(["apartment_id", "bdate"])["is_valid"].max().reset_index()
day_valid["missing_day"] = (day_valid["is_valid"] == 0).astype(int)
missing_days = day_valid.groupby("apartment_id")["missing_day"].sum()
unit["baseline_missing_days"] = (
    unit["apartment_id"].map(missing_days).fillna(0).astype(int)
)
unit["baseline_imputed_indicator"] = (unit["baseline_missing_days"] > 0).astype(int)
print("units with any fully-missing baseline day:",
      int(unit["baseline_imputed_indicator"].sum()))

# ---------------------------------------------------------------------------
# 4. Analytic-sample exclusion (plan): keep units with T* >= 0.75 * T.
# ---------------------------------------------------------------------------
def keep_period(name):
    m = unit[f"{name}_Tstar"] >= 0.75 * unit[f"{name}_T"]
    return m & unit[f"{name}_daily"].notna()


RESULTS = []


def fit_period(name, label, note):
    d = unit[keep_period(name)].copy()
    d = d[d["treatment"].isin([0, 1])]
    out = f"{name}_daily"

    # Block fixed effects: development x bedroom group x missing-baseline.
    d["block"] = (
        d["development"].astype(str)
        + "_"
        + d["bedroom_block"].astype(str)
        + "_"
        + d["baseline_imputed_indicator"].astype(str)
    )

    covars = ["baseline_energy_use"]
    if d["baseline_imputed_indicator"].nunique() > 1:
        covars.append("baseline_imputed_indicator")
    formula = f"{out} ~ treatment + " + " + ".join(covars) + " + C(block)"

    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    beta = model.params["treatment"]
    se = model.bse["treatment"]
    p = 2.0 * st.t.sf(abs(model.tvalues["treatment"]), model.df_resid)
    ci = model.conf_int().loc["treatment"].tolist()

    RESULTS.append({
        "outcome": out,
        "estimate": float(beta),
        "standard_error": float(se),
        "p_value": float(p),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": (
            f"OLS: {out} ~ treatment + baseline_energy_use + C(block); "
            f"block = development x bedroom_block x baseline_imputed_indicator "
            f"(28 levels); HC2 heteroskedasticity-robust SE; "
            f"R2={model.rsquared:.4f}; dtypes: outcome/treatment/covariates."
        ),
        "estimand": (
            f"ITT effect (beta_1) of the energy-feedback letter(s) on average "
            f"daily energy use (kWh) during the {label}."
        ),
        "decision_notes": note,
    })
    print(f"\n=== {label} ({out}) ===")
    print(f"n={int(model.nobs)}  beta1={beta:.4f}  se={se:.4f}  "
          f"p={p:.3e}  CI=({ci[0]:.4f},{ci[1]:.4f})")


fit_period(
    "one_week", "one-week outcome period (Aug 22-28, 2018)",
    "PRIMARY (RQ1). Outcome = average daily kWh over the 7-day period "
    "(period total / 7). Period total via plan missing-endpoint rule: "
    "Y = (c(t1*) - c(t0*)) * (T / T*) with t0*=first valid reading >= Aug 22 "
    "00:00 and t1*=last valid reading < Aug 29 00:00; invalid sensor readings "
    "(is_valid==0) dropped. No unit has <75% period coverage, so all 196 units "
    "are retained. Covariates: baseline_energy_use + missing-baseline indicator; "
    "block FE = development x bedroom_block x missing-baseline (HC2).",
)
fit_period(
    "eight_week", "eight-week outcome period (Aug 22-Oct 16, 2018)",
    "PRIMARY (RQ2). Outcome = average daily kWh over the 56-day period "
    "(period total / 56); identical model, covariates, block FE and HC2 SE as "
    "RQ1. All 196 units retained (>=75% period coverage).",
)
fit_period(
    "weeks_1_4", "weeks 1-4 after first letter (Aug 22-Sep 18, 2018)",
    "SECONDARY (exploratory; plan 'by week' short-period analysis). Average "
    "daily kWh over the first 28 days. Same model/SE as primary.",
)
fit_period(
    "weeks_5_8", "weeks 5-8 after first letter (Sep 19-Oct 16, 2018)",
    "SECONDARY (exploratory; plan 'by week' attenuation analysis). Average "
    "daily kWh over the final 28 days. Same model/SE as primary.",
)

with open(OUT, "w") as f:
    json.dump(RESULTS, f, indent=2)

print("\nWrote", OUT)
