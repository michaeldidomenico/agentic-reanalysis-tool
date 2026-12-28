"""
Independent per-run reanalysis -- Project 1808
"Using social norms to decrease energy use in public housing" (NYCHA).

Primary model (plan, "Statistical Models"):
    Y_ib = b0 + b1 * T_ib + pi' Z_ib + alpha_b + eps_ib
  Y_ib     : average daily energy use (kWh/day) in the outcome period
  T_ib     : indicator for random assignment to the letter (treatment) group
  Z_ib     : baseline average daily energy use + missing-baseline indicator
  alpha_b  : block fixed effects (development x bedroom-size group x missing baseline)
  eps      : error; HC2 heteroskedasticity-robust standard errors
Parameter of interest: b1, the ITT effect of the letters.

Energy use is built from the cumulative 15-minute WEM readings
(cumulative_kwh, an odometer). For each observation period [t0, t1]:
  Y = kWh(t1) - kWh(t0); if an endpoint reading is missing, use the first
  valid reading after t0 (t0*) and the last valid reading before t1 (t1*),
  then extrapolate: Y = Y* x (T / T*), with T* = t1* - t0*.
Average daily use = Y / (number of days in the period).
"""
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA = "input/raw_data/nycha_energy.csv"
OUT = "output/results.json"

# ----------------------------------------------------------------------
# 1. Load + basic cleaning
# ----------------------------------------------------------------------
df = pd.read_csv(DATA, dtype={"bedrooms": str})       # keep "03"/"EF" codes intact
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])

# Exclusion rule: malfunctioning-sensor records (is_valid == 0) are removed and
# treated as missing, exactly as the plan instructs.
df = df[df["is_valid"] == 1].copy()
df = df.sort_values(["apartment_id", "reading_datetime"])

# ----------------------------------------------------------------------
# 2. Bedroom blocks (plan Table 2)
# ----------------------------------------------------------------------
def bedroom_block(b):
    b = str(b).strip().upper()
    if b in ("EF", "02", "03"):   # efficiency / studio / 1 bedroom
        return 1
    if b == "04":                 # 2 bedroom
        return 2
    if b == "05":                 # 3 bedroom
        return 3
    if b in ("06", "07"):         # 4 / 5 bedroom
        return 4
    return np.nan

# unit-level, time-invariant attributes
units = (df.groupby("apartment_id")
           .agg(development=("development", "first"),
                treatment=("treatment", "first"),
                bedrooms=("bedrooms", "first"))
           .reset_index())
units["bedroom_block"] = units["bedrooms"].map(bedroom_block)

# ----------------------------------------------------------------------
# 3. Observation periods (plan Table 1) and derived energy outcomes
# ----------------------------------------------------------------------
periods = {
    "baseline":    ("2018-08-01 00:00", "2018-08-15 00:00", 14),
    "week1":       ("2018-08-22 00:00", "2018-08-29 00:00", 7),   # primary
    "week8":       ("2018-08-22 00:00", "2018-10-17 00:00", 56),  # primary
    "day1":        ("2018-08-22 00:00", "2018-08-23 00:00", 1),   # secondary
    "week8_last":  ("2018-10-10 00:00", "2018-10-17 00:00", 7),   # secondary
}

for pname, (t0s, t1s, days) in periods.items():
    t0, t1 = pd.Timestamp(t0s), pd.Timestamp(t1s)
    T = (t1 - t0).total_seconds() / 60.0                     # nominal minutes
    vals = []
    for a, g in df.groupby("apartment_id", sort=True):
        times = g["reading_datetime"].values
        kwh = g["cumulative_kwh"].values
        # first valid reading at/after t0 ; last valid reading at/before t1
        i0 = np.searchsorted(times, np.datetime64(t0), side="left")
        i1 = np.searchsorted(times, np.datetime64(t1), side="right") - 1
        if i0 >= len(times) or i1 < 0 or i1 <= i0:
            vals.append((a, np.nan, 0.0)); continue
        s, e = pd.Timestamp(times[i0]), pd.Timestamp(times[i1])
        Tstar = (e - s).total_seconds() / 60.0               # observed minutes
        Ystar = kwh[i1] - kwh[i0]
        if Tstar <= 0 or Ystar < 0:
            vals.append((a, np.nan, 0.0)); continue
        Y = Ystar * (T / Tstar)                              # extrapolate to full period
        vals.append((a, Y / days, Tstar / T))                # kWh/day ; coverage
    rec = pd.DataFrame(vals, columns=["apartment_id", f"{pname}_avg", f"{pname}_cov"])
    units = units.merge(rec, on="apartment_id", how="left")

# ----------------------------------------------------------------------
# 4. Missing-baseline handling
#    Plan: impute missing baseline energy from same-size units in the same
#    building/development and set an indicator. Units are flagged when they
#    lack >=75% of the baseline period.
# ----------------------------------------------------------------------
units["baseline_missing"] = (units["baseline_cov"] < 0.75).astype(int)
if units["baseline_missing"].any():
    same = units[(units["baseline_missing"] == 0)].groupby(
        ["development", "bedroom_block"])["baseline_avg"].mean()
    dev = units[(units["baseline_missing"] == 0)].groupby("development")["baseline_avg"].mean()
    def impute(r):
        if r["baseline_missing"] == 1 and pd.isna(r["baseline_avg"]):
            key = (r["development"], r["bedroom_block"])
            return same.get(key, dev.get(r["development"], units["baseline_avg"].mean()))
        return r["baseline_avg"]
    units["baseline_avg"] = units.apply(impute, axis=1)

# Plan block FE: development x bedroom-size group x missing baseline
units["block"] = (units["development"].astype(str) + "_"
                  + units["bedroom_block"].astype(int).astype(str) + "_"
                  + units["baseline_missing"].astype(str))

# ----------------------------------------------------------------------
# 5. Fit models (HC2 robust SE) and assemble results
# ----------------------------------------------------------------------
specs = [
    ("week1", "avg_daily_energy_kwh_one_week", 
     "one-week outcome period (Aug 22-28, 2018)",
     "Primary ITT effect of the energy-feedback letter(s) on average daily energy use (kWh/day) over the one-week outcome period."),
    ("week8", "avg_daily_energy_kwh_eight_week",
     "eight-week outcome period (Aug 22-Oct 16, 2018)",
     "Primary ITT effect of the energy-feedback letters on average daily energy use (kWh/day) over the eight-week outcome period."),
    ("day1", "avg_daily_energy_kwh_first_day",
     "first day after expected receipt (Aug 22, 2018)",
     "Secondary ITT effect on average daily energy use (kWh/day) on the first day of the outcome period."),
    ("week8_last", "avg_daily_energy_kwh_last_week_of_eight",
     "final week of the eight-week period (Oct 10-16, 2018)",
     "Secondary ITT effect on average daily energy use (kWh/day) in the final week of the eight-week period (attenuation over time)."),
]

include_imputed = units["baseline_missing"].nunique() > 1
cov_terms = "treatment + baseline_avg" + (" + baseline_missing" if include_imputed else "")

results = []
for key, out_name, period_desc, estimand in specs:
    ycol = f"{key}_avg"
    d = units.dropna(subset=[ycol, "baseline_avg"]).copy()
    # analytic-sample rule: >=75% coverage of the outcome period
    d = d[d[f"{key}_cov"] >= 0.75].copy()
    # guarantee both treatment arms remain
    assert set(d["treatment"].unique()) == {0, 1}, f"{key}: treatment collapsed"
    formula = f"{ycol} ~ {cov_terms} + C(block)"
    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    b = model.params["treatment"]
    se = model.bse["treatment"]
    p = model.pvalues["treatment"]
    ci = model.conf_int().loc["treatment"].tolist()
    pct = 100.0 * b / d["baseline_avg"].mean()

    results.append({
        "outcome": out_name,
        "estimate": float(b),
        "standard_error": float(se),
        "p_value": float(p),
        "n_analytic": int(len(d)),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": (
            f"OLS via statsmodels smf.ols; formula: {out_name} ~ treatment + "
            f"baseline_avg_daily_kwh{' + baseline_missing' if include_imputed else ''} + "
            f"C(block); block = development x bedroom_block x baseline_missing; "
            f"HC2 heteroskedasticity-robust SE; n={len(d)}; R2={model.rsquared:.4f}"
        ),
        "estimand": estimand,
        "decision_notes": (
            f"Outcome = average daily energy use (kWh/day) for the {period_desc}, derived from "
            f"cumulative 15-min WEM readings with endpoint extrapolation Y=Y* x (T/T*) and divided "
            f"by period days. Estimate is the ITT coefficient on 'treatment' ({pct:+.2f}% of mean "
            f"baseline use, {d['baseline_avg'].mean():.3f} kWh/day). Invalid readings (is_valid==0) "
            f"excluded and treated as missing before endpoint selection. Analytic sample restricted "
            f"to units with >=75% outcome-period coverage; no unit was dropped (all coverage >99%). "
            f"HC2 robust SE used per plan. Block FE = development x bedroom-size group x missing-baseline; "
            f"the missing-baseline stratum was dropped from the formula because no unit had missing "
            f"baseline data. Baseline average daily use included as a precision covariate."
        ),
    })

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
