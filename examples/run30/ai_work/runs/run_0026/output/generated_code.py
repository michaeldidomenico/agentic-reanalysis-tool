"""
Per-run reanalysis: NYCHA social-norms energy feedback study (Project 1808).

Estimand: intent-to-treat (ITT) effect of mailing energy-feedback letters on
average daily energy use, for two primary outcome periods (one week; eight weeks).

Data: input/raw_data/nycha_energy.csv -- unit-level cumulative kWh readings at
15-minute intervals for 196 public-housing units (7 developments).

This script is self-contained and deterministic. It:
  1. loads the raw 15-minute cumulative-kWh readings,
  2. flags malfunctioning sensor readings via `is_valid` and treats them as missing,
  3. derives average daily energy use for the baseline, one-week and eight-week periods,
  4. applies the plan's data-completeness exclusion (>=75% of period observed),
  5. fits the pre-specified OLS model with block fixed effects and HC2 robust SEs,
  6. writes output/results.json.

See work/DECISIONS.md for the rationale behind every discretionary choice.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "input" / "raw_data" / "nycha_energy.csv"
OUT = BASE / "output"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
# `bedrooms` mixes category codes ('EF','02',...) so it must be read as string.
df = pd.read_csv(RAW, dtype={"bedrooms": str}, parse_dates=["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# 15-minute energy increments from the cumulative (odometer) readings.
df["delta_kwh"] = df.groupby("apartment_id")["cumulative_kwh"].diff()

# Plan: excluded (malfunctioning-sensor) observations are treated the same as
# missing data. In this dataset invalid readings hold the previous cumulative
# value (increment == 0), i.e. the interval's energy was never recorded.
df["delta_valid"] = np.where(df["is_valid"] == 1, df["delta_kwh"], np.nan)

# ---------------------------------------------------------------------------
# 2. Observation periods (plan Table 1)
# ---------------------------------------------------------------------------
INTERVALS_PER_DAY = 96  # 24 h x 4
PERIODS = {
    # name: (start, stop, n_days)
    "baseline":   ("2018-08-01 00:00:00", "2018-08-15 00:00:00", 14),
    "one_week":   ("2018-08-22 00:00:00", "2018-08-29 00:00:00", 7),
    "eight_week": ("2018-08-22 00:00:00", "2018-10-17 00:00:00", 56),
}

# ---------------------------------------------------------------------------
# 3. Derive unit-level average daily energy use per period
# ---------------------------------------------------------------------------
def period_energy(g, start, stop, n_days):
    """Return (avg_daily_kwh, completeness_fraction, n_valid_intervals).

    Average daily energy use is derived exactly as the plan prescribes:
    the observed cumulative difference over the period is rescaled by the
    inverse of the observed time span (Y = Y* x T / T*), then divided by the
    number of days in the period.  Because invalid readings carry zero
    increments, the observed energy equals the sum of valid 15-minute
    increments; rescaling by T/T* is therefore equivalent to multiplying the
    mean valid increment by INTERVALS_PER_DAY.
    """
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(stop)
    mask = (g["reading_datetime"] > lo) & (g["reading_datetime"] <= hi)
    sub = g.loc[mask]
    n_total = n_days * INTERVALS_PER_DAY
    valid = sub["delta_valid"].dropna()
    n_valid = int(valid.shape[0])
    completeness = n_valid / n_total
    if n_valid == 0:
        return np.nan, completeness, n_valid
    avg_daily = valid.mean() * INTERVALS_PER_DAY
    return avg_daily, completeness, n_valid


units = (
    df.groupby("apartment_id")
    .agg(development=("development", "first"),
         bedrooms=("bedrooms", "first"),
         treatment=("treatment", "first"))
    .reset_index()
)

stats = {}
for name, (t0, t1, days) in PERIODS.items():
    rows = []
    for aid, g in df.groupby("apartment_id", sort=True):
        rows.append((aid,) + period_energy(g, t0, t1, days))
    s = pd.DataFrame(rows, columns=["apartment_id", f"{name}_avg_daily",
                                    f"{name}_completeness", f"{name}_n_valid"])
    stats[name] = s.set_index("apartment_id")

units = units.set_index("apartment_id").join([stats[n] for n in PERIODS]).reset_index()

# ---------------------------------------------------------------------------
# 4. Bedroom blocks (plan Table 2) and randomisation block factor
# ---------------------------------------------------------------------------
BEDROOM_BLOCK = {
    "EF": 1, "02": 1, "03": 1,   # efficiency, studio, 1 bedroom
    "04": 2,                      # 2 bedroom
    "05": 3,                      # 3 bedroom
    "06": 4, "07": 4,             # 4 bedroom, 5 bedroom
}
units["bedroom_block"] = units["bedrooms"].map(BEDROOM_BLOCK)

# Plan: units with a missing baseline day are imputed.  No unit-day in this
# dataset has zero valid readings, so no unit is flagged as imputed.  The
# indicator is still constructed for full transparency.
base_days = df[(df["reading_datetime"] >= "2018-08-01") &
               (df["reading_datetime"] < "2018-08-15")].copy()
base_days["day"] = base_days["reading_datetime"].dt.date
day_valid = base_days.groupby(["apartment_id", "day"])["is_valid"].sum()
missing_day = day_valid.groupby("apartment_id").apply(lambda s: int((s == 0).any()))
units["baseline_imputed_indicator"] = units["apartment_id"].map(missing_day).fillna(0).astype(int)

# Block factor alpha_b: development x bedroom group x missing-baseline indicator
# (plan's definition of the fixed-effect blocks).
units["block"] = (units["development"].astype(str) + "_" +
                  units["bedroom_block"].astype(str) + "_" +
                  units["baseline_imputed_indicator"].astype(str))

# ---------------------------------------------------------------------------
# 5. Analysis helper
# ---------------------------------------------------------------------------
def run_estimand(period, outcome_label, estimand_label):
    """Fit the pre-specified OLS model for one outcome period and return a result dict."""
    ycol = f"{period}_avg_daily"
    ccol = f"{period}_completeness"

    d = units.copy()
    # Data-exclusion rule: drop units missing >75% of the outcome period.
    n_before = len(d)
    d = d[d[ccol] >= 0.75].copy()
    n_excluded = n_before - len(d)
    d = d.dropna(subset=[ycol, "baseline_avg_daily", "treatment",
                         "development", "bedroom_block"])

    # Baseline covariate is always defined here (every unit has baseline data);
    # the imputation indicator has no variance in this dataset and is therefore
    # represented by the block fixed effects (it is nested within `block`).
    missing_ind_varies = d["baseline_imputed_indicator"].nunique() > 1
    covar_terms = "baseline_avg_daily"
    if missing_ind_varies:
        covar_terms += " + baseline_imputed_indicator"

    formula = f"{ycol} ~ treatment + {covar_terms} + C(block)"
    model = smf.ols(formula, data=d).fit(cov_type="HC2")

    est = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    pval = float(model.pvalues["treatment"])
    ci = model.conf_int().loc["treatment"].tolist()
    control_mean = float(d.loc[d["treatment"] == 0, ycol].mean())

    model_summary = (
        f"OLS: {ycol} ~ treatment + {covar_terms} + C(block), "
        f"heteroskedasticity-robust HC2 SEs. n={int(model.nobs)}; "
        f"parameters={int(model.df_model) + 1}; R2={model.rsquared:.4f}. "
        f"Control mean {ycol}={control_mean:.4f} kWh/day."
    )
    decision_notes = (
        f"Outcome derived from 15-min cumulative readings as mean valid increment x 96 "
        f"(plan's Y = Y* x T/T* extrapolation). Sensor-invalid readings (is_valid==0) "
        f"treated as missing and excluded from the mean; {n_excluded} unit(s) dropped by "
        f"the >=75% completeness rule. Randomisation block fixed effects = development x "
        f"bedroom group (7 x 4); the missing-baseline indicator has no variation "
        f"(every baseline day observed for every unit) and is absorbed by the block FE. "
        f"Unspecified by the plan and chosen here: HC2 SEs as stated; no additional "
        f"outlier trimming beyond the is_valid flag; ITT coefficient is the treatment term."
    )
    return {
        "outcome": outcome_label,
        "estimate": est,
        "standard_error": se,
        "p_value": pval,
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": model_summary,
        "estimand": estimand_label,
        "decision_notes": decision_notes,
    }


results = [
    run_estimand(
        "one_week",
        "Average daily energy use (kWh/day), one-week period (Aug 22-28, 2018)",
        "ITT effect of the energy-feedback letters on average daily energy use in the "
        "week after expected receipt of the first letter (Research Question 1)",
    ),
    run_estimand(
        "eight_week",
        "Average daily energy use (kWh/day), eight-week period (Aug 22-Oct 16, 2018)",
        "ITT effect of the energy-feedback letters on average daily energy use over the "
        "eight-week period after expected receipt of the first letter (Research Question 2)",
    ),
]

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2)

for r in results:
    print(f"{r['outcome']}\n  est={r['estimate']:.4f}  se={r['standard_error']:.4f}  "
          f"p={r['p_value']:.4f}  n={r['n_analytic']}  CI={r['confidence_interval']}")
print("\nWrote", OUT / "results.json")
