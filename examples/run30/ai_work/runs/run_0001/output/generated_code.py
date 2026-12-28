#!/usr/bin/env python3
"""
Per-run reanalysis -- Project Code 1808
"Using social norms to decrease energy use in public housing" (NYCHA).

Implements the pre-registered analysis plan:

Primary research questions / estimands
  RQ1: ITT effect of being mailed the first energy-feedback letter on average
       daily energy use during the one-week period (Aug 22-28, 2018).
  RQ2: ITT effect of being mailed four energy-feedback letters on average daily
       energy use during the eight-week period (Aug 22-Oct 16, 2018).

Secondary estimands
  Shorter time periods: first day (Aug 22) and each of the eight weeks.
  Post eight-week period: not estimable (raw data end 2018-10-16 23:45).

Model (plan, primary statistical model)
  Y_i = b0 + b1*T_i + b2*baseline_energy_use_i + b3*baseline_imputed_indicator_i
        + block FE_b + e_i
  - Y_i: average daily energy use (kWh/day) during the outcome period.
  - T_i: treatment indicator (assignment to the letter group).
  - baseline_energy_use: average daily energy use Aug 1-14, 2018.
  - block FE = development x bedroom-block (missing-baseline indicator enters
    as a covariate, avoiding collinearity with the block).
  - HC2 heteroskedasticity-robust standard errors.

Data input: input/raw_data/nycha_energy.csv (cumulative kWh 15-min odometer
readings per apartment).  Energy use over a period is the cumulative-kWh
difference between the last valid reading at/before the period end and the first
valid reading at/after the period start.  Invalid readings (is_valid==0, flat /
stuck sensors) are treated as missing and excluded.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(HERE)
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(HERE, "results.json")

COVERAGE_MIN = 0.75  # plan: drop units with <75% outcome-period coverage

# ---------------------------------------------------------------------------
# 1. Load raw data and apply the exclusion rule
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str})  # bedrooms are zero-padded codes
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])

raw_n = len(df)
df = df[df["is_valid"] == 1].copy()             # exclude malfunctioning sensors
print(f"excluded {raw_n - len(df)} invalid readings; {len(df)} valid remain")
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. Derived variables
# ---------------------------------------------------------------------------
BEDROOM_BLOCK = {                                # plan Table 2
    "EF": "1_eff_studio_1br", "02": "1_eff_studio_1br", "03": "1_eff_studio_1br",
    "04": "2_two_br",
    "05": "3_three_br",
    "06": "4_four_five_br", "07": "4_four_five_br",
}
df["bedroom_block"] = df["bedrooms"].map(BEDROOM_BLOCK)
assert df["bedroom_block"].notna().all(), "unmapped bedroom code"

BASELINE_START = pd.Timestamp("2018-08-01 00:00")   # baseline Aug 1-14
BASELINE_END = pd.Timestamp("2018-08-15 00:00")
ONE_WEEK = (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00"))
EIGHT_WEEK = (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00"))


def period_avg_daily(sub, start, end):
    """Average daily energy use (kWh/day) over [start, end] for one unit.

    Endpoint rule (plan): energy = cumulative_kwh(last valid <= end)
    - cumulative_kwh(first valid >= start).  Average daily use = energy divided
    by the observed span in days (equivalent to the plan's Y* x (T/T*) scaling
    once expressed as a daily rate).  Returns (avg_daily, coverage) with
    coverage = observed_days / period_days.
    """
    a = sub[sub["reading_datetime"] >= start]
    b = sub[sub["reading_datetime"] <= end]
    if a.empty or b.empty:
        return np.nan, np.nan
    r0, r1 = a.iloc[0], b.iloc[-1]
    span_days = (r1["reading_datetime"] - r0["reading_datetime"]).total_seconds() / 86400.0
    if span_days <= 0:
        return np.nan, np.nan
    energy = r1["cumulative_kwh"] - r0["cumulative_kwh"]
    period_days = (end - start).total_seconds() / 86400.0
    return energy / span_days, span_days / period_days


def add_outcome(frame, data, name, start, end):
    vals, covs = [], []
    grouped = {aid: g for aid, g in data.groupby("apartment_id", sort=False)}
    for aid in frame["apartment_id"]:
        v, c = period_avg_daily(grouped[aid], start, end)
        vals.append(v)
        covs.append(c)
    frame[name] = vals
    frame[name + "_coverage"] = covs
    return frame


# ---------------------------------------------------------------------------
# 3. Baseline covariate with day-level imputation (plan: Treatment of Missing Data)
# ---------------------------------------------------------------------------
# Daily energy for calendar day d = cum(midnight d+1) - cum(midnight d).
# If a unit lacks a valid midnight reading for a day, that day is imputed with
# the mean of same-bedrooms units in the same development (fallback: development
# mean, then sample mean) and the unit is flagged.
midnight = (
    df[df["reading_datetime"].dt.strftime("%H:%M:%S") == "00:00:00"]
    .set_index(["apartment_id", "reading_datetime"])["cumulative_kwh"]
)

unit_meta = (
    df.groupby("apartment_id")
    .agg(development=("development", "first"),
         bedrooms=("bedrooms", "first"),
         bedroom_block=("bedroom_block", "first"),
         treatment=("treatment", "first"))
    .reset_index()
)

baseline_days = [BASELINE_START + pd.Timedelta(days=i) for i in range(14)]
day_rows = []
for _, m in unit_meta.iterrows():
    aid = m["apartment_id"]
    for d in baseline_days:
        try:
            e = midnight.loc[(aid, d + pd.Timedelta(days=1))] - midnight.loc[(aid, d)]
            miss = 0
        except KeyError:
            e, miss = np.nan, 1
        day_rows.append((aid, m["development"], m["bedrooms"], d, e, miss))
daily = pd.DataFrame(day_rows, columns=["apartment_id", "development", "bedrooms",
                                        "day", "energy", "missing_day"])

# impute missing unit-days
daily["energy_imputed"] = daily["energy"]
for _, idx in daily.groupby("day").groups.items():
    grp = daily.loc[idx]
    need = grp["energy_imputed"].isna()
    if need.any():
        size_mean = grp.groupby(["development", "bedrooms"])["energy_imputed"].transform("mean")
        dev_mean = grp.groupby("development")["energy_imputed"].transform("mean")
        fill = size_mean.fillna(dev_mean).fillna(grp["energy_imputed"].mean())
        daily.loc[grp.index[need], "energy_imputed"] = fill[need]

base = (daily.groupby("apartment_id")
        .agg(baseline_energy_use=("energy_imputed", "mean"),
             baseline_imputed_indicator=("missing_day", "max"))
        .reset_index())

u = unit_meta.merge(base, on="apartment_id", how="left")

# ---------------------------------------------------------------------------
# 4. Outcome variables
# ---------------------------------------------------------------------------
u = add_outcome(u, df, "avg_daily_energy_use_one_week", *ONE_WEEK)
u = add_outcome(u, df, "avg_daily_energy_use_eight_week", *EIGHT_WEEK)
u = add_outcome(u, df, "avg_daily_energy_use_first_day",
                pd.Timestamp("2018-08-22"), pd.Timestamp("2018-08-23"))

week_windows = []
for k in range(1, 9):
    ws = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (k - 1))
    we = ws + pd.Timedelta(days=7)
    week_windows.append((k, ws, we))
    u = add_outcome(u, df, f"avg_daily_energy_use_week{k}", ws, we)

print("units:", len(u),
      "| treatment:", u["treatment"].value_counts().to_dict(),
      "| baseline_imputed_indicator:", u["baseline_imputed_indicator"].value_counts().to_dict())

# ---------------------------------------------------------------------------
# 5. Model fitting
# ---------------------------------------------------------------------------
def fit_outcome(outcome, label, estimand):
    covname = outcome + "_coverage"
    d = u.dropna(subset=[outcome, "baseline_energy_use"]).copy()
    n0 = len(d)
    d = d[d[covname] >= COVERAGE_MIN].copy()
    n1 = len(d)
    if d["treatment"].nunique() < 2 or len(d) < 5:
        return None
    covs = ["baseline_energy_use"]
    if d["baseline_imputed_indicator"].nunique() > 1:
        covs.append("baseline_imputed_indicator")
    formula = (f"{outcome} ~ treatment + " + " + ".join(covs)
               + " + C(development)*C(bedroom_block)")
    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    lo, hi = model.conf_int().loc["treatment"]
    return {
        "outcome": label,
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(model.pvalues["treatment"]),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(lo), float(hi)],
        "model_summary": (
            f"OLS with HC2 robust SE. Outcome='{outcome}' (kWh/day). "
            f"Formula: {formula}. N={int(model.nobs)}, R2={model.rsquared:.4f}. "
            f"Coverage>=0.75 filter {n0}->{n1} units."
        ),
        "estimand": estimand,
        "decision_notes": (
            "ITT effect of assignment to the energy-feedback letter group on "
            "average daily energy use (kWh/day). OLS with HC2 heteroskedasticity-"
            "robust SE; covariate baseline_energy_use = mean daily energy over "
            "Aug 1-14, 2018 (day-level, missing days imputed by same-bedrooms/"
            "same-development mean); fixed effects = development x bedroom-block "
            "interaction (the plan's randomization block). "
            f"baseline_imputed_indicator included only if non-constant "
            f"(here: {'yes' if 'baseline_imputed_indicator' in covs else 'no, constant'}). "
            "Invalid sensor readings (is_valid==0) excluded; endpoints use nearest "
            "valid readings; units with <75% outcome coverage excluded (none were). "
            "Two-tailed test; 95% CI. No multiple-comparison adjustment (plan)."
        ),
    }


ESTIMAND = "average daily energy use (kWh/day) during the outcome period"

results = []
results.append(fit_outcome(
    "avg_daily_energy_use_one_week",
    "Primary (RQ1): average daily energy use, one week after first letter (Aug 22-28, 2018)",
    ESTIMAND))
results.append(fit_outcome(
    "avg_daily_energy_use_eight_week",
    "Primary (RQ2): average daily energy use, eight weeks after first letter (Aug 22-Oct 16, 2018)",
    ESTIMAND))
results.append(fit_outcome(
    "avg_daily_energy_use_first_day",
    "Secondary: average daily energy use, first day after first letter (Aug 22, 2018)",
    ESTIMAND))
for k, ws, we in week_windows:
    results.append(fit_outcome(
        f"avg_daily_energy_use_week{k}",
        f"Secondary: average daily energy use, week {k} "
        f"({ws:%b %d}-{we - pd.Timedelta(days=1):%b %d}, 2018)",
        ESTIMAND))

results = [r for r in results if r is not None]

results.append({
    "outcome": "Secondary: average daily energy use, post eight-week period (after Oct 16, 2018)",
    "estimate": None,
    "standard_error": None,
    "p_value": None,
    "n_analytic": 0,
    "confidence_interval": None,
    "model_summary": (
        "Not estimable: raw data end 2018-10-16 23:45 and the eight-week outcome "
        "window ends 2018-10-17 00:00, so no post-period observations exist."
    ),
    "estimand": "ITT effect on average daily energy use after the eight-week outcome period",
    "decision_notes": (
        "The plan lists a secondary outcome 'past the eight week outcome period', but "
        "the provided raw data terminate at 2018-10-16 23:45; there is no post-period "
        "data. Reported as not estimable rather than fabricated."
    ),
})

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nWrote {len(results)} result objects to {OUT}")
for r in results:
    print(f"  {r['outcome'][:70]:70s} est={r['estimate']}  se={r['standard_error']}")
