"""
Reanalysis of OES project 1808: "Using social norms to decrease energy use in
public housing".

Independent per-run analysis. Plan: plan_text.md. Data: input/raw_data/nycha_energy.csv.

Both primary research questions are answered with the plan's primary model:

    Y_ib = b0 + b1*T_ib + pi'*Z'_ib + alpha_b + eps_ib

where
  Y_ib   = average daily energy use during the one-week or eight-week outcome period,
  T_ib   = treatment indicator,
  Z'_ib  = (baseline average daily energy use, missing-baseline indicator),
  alpha_b= block fixed effects (development x bedroom-size group),
  HC2 heteroskedasticity-robust standard errors.

See work/DECISIONS.md for every choice not fixed by the plan.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

RUN_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT_PATH = RUN_DIR / "output" / "results.json"

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
raw = pd.read_csv(DATA_PATH, parse_dates=["reading_datetime"], dtype={"bedrooms": str})
raw = raw.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. Bedroom blocks (plan, Table 2)
# ---------------------------------------------------------------------------
BEDROOM_BLOCK = {
    "EF": 1, "02": 1, "03": 1,   # efficiency, studio, 1 bedroom
    "04": 2,                      # 2 bedroom
    "05": 3,                      # 3 bedroom
    "06": 4, "07": 4,             # 4 bedroom, 5 bedroom
}
raw["bedroom_block"] = raw["bedrooms"].map(BEDROOM_BLOCK)
assert raw["bedroom_block"].notna().all(), "unmapped bedroom code"

# Long-form unit metadata
units = (raw.groupby("apartment_id")
         .agg(development=("development", "first"),
              bedrooms=("bedrooms", "first"),
              bedroom_block=("bedroom_block", "first"),
              treatment=("treatment", "first"))
         .reset_index())

# Only VALID WEM readings may be used (plan: exclude malfunctioning sensors).
valid = raw[raw["is_valid"] == 1].copy()

# ---------------------------------------------------------------------------
# 3. Period energy use via bracketing valid endpoints (plan transformation)
#    Y* = cum(t1*) - cum(t0*);  Y = Y* * (T / T*)
# ---------------------------------------------------------------------------
def period_energy(t0, t1, label):
    """Return per-unit total & average daily energy use for [t0, t1)."""
    t0 = pd.Timestamp(t0)
    t1 = pd.Timestamp(t1)
    sub = valid[(valid["reading_datetime"] >= t0) & (valid["reading_datetime"] <= t1)]
    g = sub.groupby("apartment_id")
    t0_star = g["reading_datetime"].min()
    t1_star = g["reading_datetime"].max()
    first_kwh = g["cumulative_kwh"].first()   # value at t0_star (sorted by time)
    last_kwh = g["cumulative_kwh"].last()     # value at t1_star
    T = (t1 - t0).total_seconds() / 60.0          # minutes, nominal period
    T_star = (t1_star - t0_star).dt.total_seconds() / 60.0
    Y_star = last_kwh - first_kwh
    Y = Y_star * (T / T_star)                     # extrapolate to full period
    out = pd.DataFrame({
        "apartment_id": t0_star.index,
        f"{label}_T_star_min": T_star.values,
        f"{label}_coverage": (T_star / T).values,
        f"{label}_total_kwh": Y.values,
        f"{label}_daily_kwh": (Y / (T / 1440.0)).values,
    })
    return out, T

BASE_T0, BASE_T1 = "2018-08-01 00:00", "2018-08-15 00:00"
WEEK_T0, WEEK_T1 = "2018-08-22 00:00", "2018-08-29 00:00"
EIGHT_T0, EIGHT_T1 = "2018-08-22 00:00", "2018-10-17 00:00"

week_df, _ = period_energy(WEEK_T0, WEEK_T1, "week")
eight_df, _ = period_energy(EIGHT_T0, EIGHT_T1, "eight")

# ---------------------------------------------------------------------------
# 4. Baseline average daily energy use, with day-level missing-data imputation
#    (plan: missing baseline day imputed as mean of same-size units in the
#    same development on that day; dichotomous missing indicator).
# ---------------------------------------------------------------------------
base_days = pd.date_range(BASE_T0, BASE_T1, freq="D", inclusive="left")  # 14 days
base_wide = None
for day in base_days:
    day_start = day
    day_end = day + pd.Timedelta(days=1)
    obs = raw[(raw["reading_datetime"] == day_start) | (raw["reading_datetime"] == day_end)]
    # a day is usable only when BOTH 00:00 endpoints exist and are valid
    piv = obs.pivot_table(index="apartment_id", columns="reading_datetime",
                          values="cumulative_kwh", aggfunc="first")
    vpiv = obs[obs["is_valid"] == 1].pivot_table(
        index="apartment_id", columns="reading_datetime",
        values="cumulative_kwh", aggfunc="first")
    if day_start not in piv.columns or day_end not in piv.columns:
        col = pd.Series(np.nan, index=units["apartment_id"])
    else:
        both_valid = (piv[day_start].notna() & piv[day_end].notna()
                      & vpiv.get(day_start, pd.Series(dtype=float)).notna()
                      & vpiv.get(day_end, pd.Series(dtype=float)).notna())
        daily = (piv[day_end] - piv[day_start]).where(both_valid)
        col = daily
    col.name = day.date().isoformat()
    base_wide = col.to_frame() if base_wide is None else base_wide.join(col, how="outer")

base_wide = base_wide.reindex(units["apartment_id"])
meta = units.set_index("apartment_id")[["development", "bedroom_block"]]
base_wide = base_wide.join(meta)

baseline_missing = base_wide[base_days.strftime("%Y-%m-%d").tolist()].isna()

# Impute each missing day: unit-size (development x bedroom_block) mean, then
# development mean, then overall day mean.
filled = base_wide.copy()
day_cols = base_days.strftime("%Y-%m-%d").tolist()
for c in day_cols:
    s = filled[c]
    by_size = s.groupby([filled["development"], filled["bedroom_block"]]).transform("mean")
    by_dev = s.groupby(filled["development"]).transform("mean")
    overall = s.mean()
    s = s.fillna(by_size).fillna(by_dev).fillna(overall)
    filled[c] = s

baseline_daily = filled[day_cols].mean(axis=1)
baseline_imputed = baseline_missing.any(axis=1).astype(int)  # 1 if any day imputed

baseline_df = pd.DataFrame({
    "apartment_id": filled.index,
    "baseline_energy_use": baseline_daily.values,
    "baseline_imputed_indicator": baseline_imputed.values,
}).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 5. Assemble analytic (unit-level) frame and apply coverage exclusion
#    (plan: include units with T* >= 0.75 * T for the relevant period).
# ---------------------------------------------------------------------------
an = (units
      .merge(baseline_df, on="apartment_id", how="left")
      .merge(week_df.drop(columns=["week_T_star_min"]), on="apartment_id", how="left")
      .merge(eight_df.drop(columns=["eight_T_star_min"]), on="apartment_id", how="left"))

print("Coverage (T*/T) summary:")
print(an[["week_coverage", "eight_coverage"]].describe().to_string())
print("Units failing 0.75 coverage (week / eight):",
      int((an["week_coverage"] < 0.75).sum()), int((an["eight_coverage"] < 0.75).sum()))
print("Baseline imputed indicator counts:", an["baseline_imputed_indicator"].value_counts().to_dict())

# ---------------------------------------------------------------------------
# 6. Fit primary models with HC2 robust standard errors
# ---------------------------------------------------------------------------
def fit_outcome(frame, outcome_col, outcome_label, estimand_label):
    f = f"{outcome_col} ~ treatment + baseline_energy_use + baseline_imputed_indicator + C(development) * C(bedroom_block)"
    model = smf.ols(f, data=frame)
    res = model.fit(cov_type="HC2")
    coef = res.params["treatment"]
    se = res.bse["treatment"]
    # Small-sample inference: use the t distribution with model residual df
    # (Stata-style). A normal approximation underflows for these extreme t
    # statistics, so t-based p-values/CI are reported (see DECISIONS.md).
    df_resid = int(res.df_resid)
    tcrit = stats.t.ppf(0.975, df_resid)
    pval = float(2.0 * stats.t.sf(abs(coef / se), df_resid))
    ci = [float(coef - tcrit * se), float(coef + tcrit * se)]
    ctrl_mean = float(frame[outcome_col][frame["treatment"] == 0].mean())
    summary = (
        f"OLS (HC2 heteroskedasticity-robust SEs): {f}; N={int(res.nobs)}; df_resid={df_resid}; "
        f"R2={res.rsquared:.4f}; adj R2={res.rsquared_adj:.4f}; F={res.fvalue:.2f}; "
        f"treatment coef={coef:.5f} kWh/day (= {100.0*coef/ctrl_mean:.2f}% of control mean {ctrl_mean:.3f}); "
        f"SE={se:.5f}; 95% CI=[{ci[0]:.5f}, {ci[1]:.5f}] (t, df={df_resid}); p={pval:.3e}"
    )
    return {
        "outcome": outcome_label,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(res.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": summary,
        "estimand": estimand_label,
        "decision_notes": "",
    }

week_frame = an[an["week_coverage"] >= 0.75].copy()
eight_frame = an[an["eight_coverage"] >= 0.75].copy()

results = []
results.append(fit_outcome(
    week_frame, "week_daily_kwh",
    "Average daily energy use, one week after expected receipt of the first letter (Aug 22-28, 2018)",
    "ITT effect of assignment to energy-feedback letters on average daily energy use in the one-week outcome period (kWh/day)",
))
results.append(fit_outcome(
    eight_frame, "eight_daily_kwh",
    "Average daily energy use, eight weeks after expected receipt of the first letter (Aug 22-Oct 16, 2018)",
    "ITT effect of assignment to energy-feedback letters on average daily energy use in the eight-week outcome period (kWh/day)",
))

NOTES = (
    "Endpoint-difference energy use: Y*=cum(t1*)-cum(t0*) using the first valid reading at/after the "
    "period start and the last valid reading at/before the period end, extrapolated as Y=Y* x (T/T*); "
    "invalid (is_valid==0) readings excluded. Outcome = Y / days in period (one-week=7, eight-week=56). "
    "Baseline = mean of 14 daily values (Aug 1-14); a baseline day is missing when either 00:00 boundary "
    "reading is invalid, and is imputed with the same-(development x bedroom_block) mean (fallback: "
    "development mean, then overall day mean); baseline_imputed_indicator=1 if any of the 14 days was "
    "imputed. Fixed effects = development x bedroom-size-group interaction (the randomization block); "
    "baseline_imputed_indicator is included as a model covariate rather than as a third blocking factor "
    "because it is nested in the randomization block (avoids rank deficiency). HC2 heteroskedasticity-"
    "robust SEs (plan-explicit). 95% two-sided CIs. No units failed the T*>=0.75T coverage rule, so the "
    "analytic sample equals all 196 units for both outcomes. No multiple-comparison adjustment (plan)."
)
for r in results:
    r["decision_notes"] = NOTES

OUT_PATH.write_text(json.dumps(results, indent=2))
print("\nWrote", OUT_PATH)
print(json.dumps(results, indent=2))
