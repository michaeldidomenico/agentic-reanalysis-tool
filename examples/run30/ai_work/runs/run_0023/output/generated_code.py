"""
Per-run reanalysis -- OES/GSA project 1808:
"Using social norms to decrease energy use in public housing" (NYCHA).

Executed analysis for run_0023.  Self-contained: reads only
input/raw_data/nycha_energy.csv and writes output/results.json.

Plan (plan_text.md) key requirements honoured here
--------------------------------------------------
* Raw data are unit-level cumulative kWh readings at 15-minute intervals from
  Wireless Energy Modules; columns: apartment_id, development, bedrooms,
  treatment, reading_datetime, cumulative_kwh, is_valid.
* Energy use over [t0, t1] = cumulative_kwh(t1) - cumulative_kwh(t0), where
  t0 = 00:00 on the first day and t1 = 00:00 on the day AFTER the last day of
  the observation period.
* Missing endpoints: use the nearest valid readings t0*/t1* and extrapolate
  the total energy  Y = Y* x (T / T*)  (T = nominal length of the period).
* Primary outcomes = average DAILY energy use for
      RQ1 one week   : 2018-08-22 .. 2018-08-28   (T = 7 d)
      RQ2 eight weeks: 2018-08-22 .. 2018-10-16   (T = 56 d)
* Baseline covariate period: 2018-08-01 .. 2018-08-14 (T = 14 d).
* Primary model:  Y_ib = b0 + b1*T_ib + Z'_ib*pi + alpha_b + e_ib
      Y = average daily energy use; T = treatment indicator;
      Z = baseline average daily energy use + missing-baseline indicator;
      alpha_b = block fixed effects (development x bedroom-size group).
* Heteroskedasticity-robust HC2 standard errors; two-tailed tests;
  no multiple-comparison adjustment.
* Analytic sample excludes is_valid == 0 records (treated as missing) and units
  observed for < 75% of the outcome period.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(HERE)
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(RUN_DIR, "output", "results.json")

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str})
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. Observation periods
# ---------------------------------------------------------------------------
D = lambda s: pd.Timestamp(s)
BASELINE = (D("2018-08-01"), D("2018-08-15"))       # 14 days
ONE_WEEK = (D("2018-08-22"), D("2018-08-29"))       # 7 days
EIGHT_WEEK = (D("2018-08-22"), D("2018-10-17"))     # 56 days
# Weekly sub-periods inside the eight-week window (post first letter, Aug 22)
WEEKS = {}
for k in range(8):
    start = D("2018-08-22") + pd.Timedelta(days=7 * k)
    WEEKS[f"week{k + 1}"] = (start, start + pd.Timedelta(days=7))

# Bedroom blocks -- plan Table 2
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}


def period_energy(sub, start, stop):
    """Total kWh over [start, stop] with plan endpoint extrapolation.

    t0* = first valid reading at/after start; t1* = last valid reading at/before
    stop; Y = (cum(t1*) - cum(t0*)) * T / T*.
    Returns (Y_kwh, Tstar_days, T_days).
    """
    v = sub.loc[(sub["is_valid"] == 1) & (sub["reading_datetime"] >= start)
                & (sub["reading_datetime"] <= stop)]
    T = (stop - start).total_seconds() / 86400.0
    if v.empty:
        return np.nan, 0.0, T
    t0 = v["reading_datetime"].min()
    t1 = v["reading_datetime"].max()
    Tstar = (t1 - t0).total_seconds() / 86400.0
    if Tstar <= 0:
        return np.nan, 0.0, T
    y_star = (v.loc[v["reading_datetime"] == t1, "cumulative_kwh"].iloc[0]
              - v.loc[v["reading_datetime"] == t0, "cumulative_kwh"].iloc[0])
    return y_star * (T / Tstar), Tstar, T


# ---------------------------------------------------------------------------
# 3. Aggregate to the unit level
# ---------------------------------------------------------------------------
all_periods = {"baseline": BASELINE, "one_week": ONE_WEEK,
               "eight_week": EIGHT_WEEK, **WEEKS}

rows = []
for ap, sub in df.groupby("apartment_id", sort=True):
    rec = {"apartment_id": ap,
           "development": int(sub["development"].iloc[0]),
           "bedrooms": str(sub["bedrooms"].iloc[0]),
           "treatment": int(sub["treatment"].iloc[0])}
    for name, (s, e) in all_periods.items():
        y, tstar, t = period_energy(sub, s, e)
        rec[f"{name}_kwh"] = y
        rec[f"{name}_Tstar_frac"] = tstar / t
        rec[f"{name}_avg_daily"] = y / t if t > 0 else np.nan
    # baseline-missing flag: any fully-missing baseline day
    bd = sub.loc[(sub["reading_datetime"] >= BASELINE[0])
                 & (sub["reading_datetime"] < BASELINE[1])].copy()
    bd["day"] = bd["reading_datetime"].dt.floor("D")
    rec["baseline_missing"] = int((bd.groupby("day")["is_valid"].sum() == 0).sum() > 0)
    rows.append(rec)

unit = pd.DataFrame(rows)
unit["bedroom_block"] = unit["bedrooms"].map(BEDROOM_BLOCK)
unit["block"] = unit["development"].astype(str) + "_" + unit["bedroom_block"].astype(str)
unit["baseline_avg_daily"] = unit["baseline_kwh"] / 14.0
# Imputation trigger: any fully-missing baseline day, or a truncated baseline
# window.  Imputed baseline values are replaced by the same development x
# bedroom-block mean.
unit["baseline_imputed"] = ((unit["baseline_missing"] == 1)
                            | (unit["baseline_Tstar_frac"] < 0.999)).astype(int)
flag = unit["baseline_imputed"] == 1
if flag.any():
    grp = unit.groupby(["development", "bedroom_block"])["baseline_avg_daily"].transform("mean")
    unit.loc[flag, "baseline_avg_daily"] = unit.loc[flag, "baseline_avg_daily"].fillna(grp[flag])
unit["baseline_avg_daily"] = unit["baseline_avg_daily"].fillna(unit["baseline_avg_daily"].mean())


# ---------------------------------------------------------------------------
# 4. Estimation: OLS + block FE + baseline covariate + HC2 robust SEs
# ---------------------------------------------------------------------------
def fit_model(data, outcome_col, outcome_label, estimand, notes):
    d = data.dropna(subset=[outcome_col, "baseline_avg_daily", "treatment"]).copy()
    frac_col = outcome_col.replace("_avg_daily", "_Tstar_frac")
    d = d[d[frac_col] >= 0.75].copy()          # >= 75% of period observed
    d["treatment"] = d["treatment"].astype(int)

    formula = f"{outcome_col} ~ treatment + baseline_avg_daily"
    if d["baseline_imputed"].nunique() > 1:
        formula += " + baseline_imputed"
    if d["block"].nunique() > 1:
        formula += " + C(block)"
    else:
        formula += " + C(development)"

    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    beta, se = model.params["treatment"], model.bse["treatment"]
    p = float(model.pvalues["treatment"])
    ci = model.conf_int().loc["treatment"]

    summary = {
        "formula": formula,
        "model_family": "OLS",
        "vcov_type": "HC2 (heteroskedasticity-robust)",
        "n_analytic": int(model.nobs),
        "r_squared": round(float(model.rsquared), 6),
        "adj_r_squared": round(float(model.rsquared_adj), 6),
        "residual_std_kwh_per_day": round(float(np.sqrt(model.mse_resid)), 6),
        "mean_outcome_kwh_per_day": round(float(d[outcome_col].mean()), 6),
        "sd_outcome_kwh_per_day": round(float(d[outcome_col].std()), 6),
        "baseline_coef_kwh_per_day": round(float(model.params.get("baseline_avg_daily", np.nan)), 6),
        "n_blocks": int(d["block"].nunique()),
        "n_treated": int((d["treatment"] == 1).sum()),
        "n_control": int((d["treatment"] == 0).sum()),
    }
    return {
        "outcome": outcome_label,
        "estimate": round(float(beta), 6),
        "standard_error": round(float(se), 6),
        "p_value": float(f"{p:.6g}"),
        "n_analytic": int(model.nobs),
        "confidence_interval": [round(float(ci.iloc[0]), 6), round(float(ci.iloc[1]), 6)],
        "model_summary": summary,
        "estimand": estimand,
        "decision_notes": notes,
    }


results = []

results.append(fit_model(
    unit, "one_week_avg_daily",
    "Average daily energy use (kWh/day), one-week outcome period (2018-08-22 to 2018-08-28)",
    "ITT effect of energy-feedback letter assignment on average daily energy use during the "
    "week after the first letter (RQ1, primary).",
    "PRIMARY RQ1. Y = (cum_kwh(2018-08-29 00:00) - cum_kwh(2018-08-22 00:00)) / 7; is_valid==0 "
    "treated as missing; endpoint extrapolation Y=Y*(T/T*). Units with <75% of the 7-day window "
    "observed excluded (none). Model: OLS with baseline average daily energy use (Aug 1-14) as "
    "covariate and development x bedroom-block fixed effects; HC2 robust SEs (plan text mandates "
    "HC2; the advisory spec's 'nonrobust' is overridden). No multiplicity adjustment."))

results.append(fit_model(
    unit, "eight_week_avg_daily",
    "Average daily energy use (kWh/day), eight-week outcome period (2018-08-22 to 2018-10-16)",
    "ITT effect of energy-feedback letter assignment on average daily energy use during the "
    "eight weeks after the first letter (RQ2, primary).",
    "PRIMARY RQ2. Y = (cum_kwh(2018-10-17 00:00) - cum_kwh(2018-08-22 00:00)) / 56. Data end "
    "2018-10-16 23:45, so the last valid reading proxies the 00:00 endpoint and Y is rescaled by "
    "T/T*. Same covariates, FE, exclusions and HC2 SEs as RQ1. One-week period is embedded in this "
    "window; per the plan no multiplicity adjustment is made."))

for wk in [f"week{k}" for k in range(2, 9)]:
    s, e = WEEKS[wk]
    results.append(fit_model(
        unit, f"{wk}_avg_daily",
        f"Average daily energy use (kWh/day), {wk} ({s.date()} to {e.date()})",
        f"Secondary/exploratory ITT effect on average daily energy use during {wk} of the "
        "post-letter period (attenuation-over-time analysis).",
        "SECONDARY (exploratory, plan's 'by week' secondary outcome). Weekly average daily energy "
        "use inside the eight-week window; week 1 (2018-08-22..28) is the primary one-week "
        "estimand and is reported as RQ1. Same covariates, FE, exclusions and HC2 SEs. Purely "
        "exploratory; no confirmatory inference."))

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(f"Wrote {OUT}  ({len(results)} result objects)")
for r in results:
    print(f"  {r['outcome'][:72]:72s} beta={r['estimate']:+.4f} se={r['standard_error']:.4f} "
          f"p={r['p_value']:.3g} n={r['n_analytic']}")
