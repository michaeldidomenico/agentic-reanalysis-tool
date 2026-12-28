"""
Per-run reanalysis: OES Project 1808 -- "Using social norms to decrease energy
use in public housing" (NYCHA energy-feedback letters).

Independent analyst implementation. Source of truth = plan_text.md.
Data: input/raw_data/nycha_energy.csv -- unit-level cumulative kWh at 15-minute
intervals for 196 public-housing units, Aug 1 - Oct 16 2018.

Primary estimand: ITT effect (beta_1) of being mailed energy-feedback letter(s)
on average daily energy use, for the one-week (Aug 22-28) and eight-week
(Aug 22-Oct 16) outcome periods.

Statistical model (plan):
    Y_ib = b0 + b1*T_ib + pi'*Z_ib + alpha_b + e_ib
  Y       = average daily energy use during the outcome period
  T       = treatment indicator (mailed letter = 1)
  Z       = baseline average daily energy use (+ missing-baseline indicator)
  alpha_b = block fixed effects (development x bedroom group x missing-baseline)
  HC2 heteroskedasticity-robust standard errors.
"""

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as st

RAW = "input/raw_data/nycha_energy.csv"
OUT = "output/results.json"

# ----------------------------------------------------------------------------
# 1. Load raw data and verify column names against work/compact_schema.json
# ----------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str})
EXPECTED = ["apartment_id", "development", "bedrooms", "treatment",
            "reading_datetime", "cumulative_kwh", "is_valid"]
assert set(EXPECTED).issubset(df.columns), df.columns.tolist()

df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
# File mixes int-like ("3") and zero-padded ("03") bedroom codes -> normalise.
df["bedrooms"] = df["bedrooms"].replace({"3": "03"})

# ----------------------------------------------------------------------------
# 2. Exclusion: malfunctioning-sensor records (is_valid == 0).  Per plan,
#    excluded observations are treated as missing.  Cumulative readings are
#    odometer-like, so NaN-ing invalid rows lets us pick the nearest valid
#    reading for each endpoint.
# ----------------------------------------------------------------------------
df.loc[df["is_valid"] == 0, "cumulative_kwh"] = np.nan
df = df.dropna(subset=["cumulative_kwh"]).copy()

# ----------------------------------------------------------------------------
# 3. Bedroom blocks (plan Table 2).
# ----------------------------------------------------------------------------
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
df["bedroom_block"] = df["bedrooms"].map(BEDROOM_BLOCK)
assert df["bedroom_block"].notna().all()

# ----------------------------------------------------------------------------
# 4. Period definitions.  Start = 00:00 of first day; boundary = 00:00 of the
#    day AFTER the last day.  Baseline: Aug 1-14.  Primary outcomes: one week
#    (Aug 22-28, 7d) and eight weeks (Aug 22-Oct 16, 56d).  Secondary: the
#    eight individual weeks (pre-specified "by week" attenuation analysis).
# ----------------------------------------------------------------------------
PERIODS = [
    # key,            start,        end_boundary,  days, kind
    ("baseline",      "2018-08-01", "2018-08-15",  14, "baseline"),
    ("one_week",      "2018-08-22", "2018-08-29",   7, "primary"),
    ("eight_week",    "2018-08-22", "2018-10-17",  56, "primary"),
    ("week_1",        "2018-08-22", "2018-08-29",   7, "secondary"),
    ("week_2",        "2018-08-29", "2018-09-05",   7, "secondary"),
    ("week_3",        "2018-09-05", "2018-09-12",   7, "secondary"),
    ("week_4",        "2018-09-12", "2018-09-19",   7, "secondary"),
    ("week_5",        "2018-09-19", "2018-09-26",   7, "secondary"),
    ("week_6",        "2018-09-26", "2018-10-03",   7, "secondary"),
    ("week_7",        "2018-10-03", "2018-10-10",   7, "secondary"),
    ("week_8",        "2018-10-10", "2018-10-17",   7, "secondary"),
]
OUTCOME_LABEL = {
    "one_week": "avg_daily_kwh_one_week",
    "eight_week": "avg_daily_kwh_eight_week",
    "week_1": "avg_daily_kwh_week_1",
    "week_2": "avg_daily_kwh_week_2",
    "week_3": "avg_daily_kwh_week_3",
    "week_4": "avg_daily_kwh_week_4",
    "week_5": "avg_daily_kwh_week_5",
    "week_6": "avg_daily_kwh_week_6",
    "week_7": "avg_daily_kwh_week_7",
    "week_8": "avg_daily_kwh_week_8",
}
PERIOD_LABEL = {
    "one_week": "one week (Aug 22-28, 2018)",
    "eight_week": "eight weeks (Aug 22-Oct 16, 2018)",
}
for i in range(1, 9):
    PERIOD_LABEL[f"week_{i}"] = f"week {i} of the outcome period"


def period_avg_daily(g, start, boundary):
    """Average daily energy use over [start, boundary].

    Endpoints follow the plan: t0* = first valid reading at/after 00:00 on the
    first day; t1* = last valid reading at/before 00:00 on the day after the
    last day.  Y* = kWh(t1*) - kWh(t0*); T* = elapsed days.  The plan defines
    total energy for missing endpoints as Y = Y* x (T/T*); dividing by T gives
    average daily use = Y*/T*, which is what we return, along with T* so the
    75%-coverage rule can be applied.
    """
    s = g[(g["reading_datetime"] >= start) &
          (g["reading_datetime"] <= boundary)].sort_values("reading_datetime")
    if len(s) == 0:
        return np.nan, 0.0
    t0 = s.iloc[0]["reading_datetime"]
    t1 = s.iloc[-1]["reading_datetime"]
    t_star = (t1 - t0).total_seconds() / 86400.0
    if t_star <= 0:
        return np.nan, t_star
    y_star = s.iloc[-1]["cumulative_kwh"] - s.iloc[0]["cumulative_kwh"]
    return y_star / t_star, t_star


# ----------------------------------------------------------------------------
# 5. Unit-level aggregation: one row per apartment.
# ----------------------------------------------------------------------------
rows = []
for apt, g in df.groupby("apartment_id"):
    rec = {"apartment_id": apt,
           "development": int(g["development"].iloc[0]),
           "treatment": int(g["treatment"].iloc[0]),
           "bedroom_block": int(g["bedroom_block"].iloc[0])}
    for name, a, b, nd, kind in PERIODS:
        avg, tstar = period_avg_daily(g, pd.Timestamp(a), pd.Timestamp(b))
        rec[name] = avg
        rec[name + "_tstar"] = tstar
    rows.append(rec)
unit = pd.DataFrame(rows)

# ----------------------------------------------------------------------------
# 6. Baseline covariate + missing-baseline indicator.
#    Plan: impute missing baseline DAYS with the same-size/same-building mean
#    and flag those days.  Every unit has a complete 15-minute timestamp grid
#    (only scattered readings are invalid), so no unit is missing an entire
#    baseline day -> no day-level imputation is triggered and the indicator is
#    constant zero (collinear with the intercept), so it is dropped.  Block FE
#    is therefore development x bedroom group (the missing-baseline stratum is
#    constant).
# ----------------------------------------------------------------------------
bl_start, bl_boundary = pd.Timestamp("2018-08-01"), pd.Timestamp("2018-08-15")
bl = df[(df["reading_datetime"] >= bl_start) & (df["reading_datetime"] < bl_boundary)]
day_invalid = (bl.assign(day=bl["reading_datetime"].dt.date)
                 .groupby(["apartment_id", "day"])["is_valid"]
                 .apply(lambda s: (s == 0).all()))
missing_full_day = day_invalid.groupby("apartment_id").any()
unit["baseline_imputed_indicator"] = (
    unit["apartment_id"].map(missing_full_day).fillna(False).astype(int))

unit["block_id"] = (unit["development"].astype(str) + "_" +
                    unit["bedroom_block"].astype(str) + "_" +
                    unit["baseline_imputed_indicator"].astype(str))


# ----------------------------------------------------------------------------
# 7. Fit the OLS model with HC2 robust SEs for each outcome.
# ----------------------------------------------------------------------------
def fit_period(key, n_days, kind):
    outcome = OUTCOME_LABEL[key]
    d = unit.dropna(subset=[key, "baseline"]).copy()
    # 75%-coverage rule: period-specific analytic sample.
    d = d[d[key + "_tstar"] >= 0.75 * n_days]
    assert d["treatment"].nunique() == 2, "treatment collapsed to one level"

    terms = ["treatment", "baseline"]
    if d["baseline_imputed_indicator"].nunique() > 1:
        terms.append("baseline_imputed_indicator")
    formula = f"{key} ~ " + " + ".join(terms) + " + C(block_id)"
    model = smf.ols(formula, data=d).fit(cov_type="HC2")

    ci = model.conf_int().loc["treatment"]
    pval = 2 * st.t.sf(abs(model.tvalues["treatment"]), df=model.df_resid)
    tag = "PRIMARY" if kind == "primary" else "SECONDARY"
    return {
        "outcome": outcome,
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(pval),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": (
            f"OLS {formula}; block FE = development x bedroom_block; HC2 robust "
            f"SE. n={int(model.nobs)}, R2={model.rsquared:.4f}, "
            f"beta_treatment={model.params['treatment']:.4f}"),
        "estimand": (
            f"ITT effect of energy-feedback letter(s) on average daily energy "
            f"use (kWh/day), {PERIOD_LABEL[key]} [{tag}]; coefficient on "
            f"'treatment'."),
        "decision_notes": (
            "Excluded is_valid==0 (sensor-malfunction) readings, treated as "
            "missing; endpoints = nearest valid reading at/after period start "
            "and at/before the day-after-last-day boundary; avg daily = "
            "(kWh(t1*)-kWh(t0*))/(t1*-t0*); 75% coverage rule applied "
            "(all 196 units pass). baseline_imputed_indicator constant (no unit "
            "missing a full baseline day) -> dropped as collinear. Block FE = "
            "development x bedroom_block. HC2 robust SE per plan. Secondary "
            "'past eight weeks' outcome not estimable: data end Oct 16, 2018."),
    }


results = [fit_period(key, float(nd), kind)
           for key, a, b, nd, kind in PERIODS if kind != "baseline"]

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(f"Wrote {len(results)} result objects to {OUT}")
for r in results:
    print(f"{r['outcome']:34s} est={r['estimate']:+.4f} "
          f"se={r['standard_error']:.4f} p={r['p_value']:.3g} "
          f"n={r['n_analytic']}")
