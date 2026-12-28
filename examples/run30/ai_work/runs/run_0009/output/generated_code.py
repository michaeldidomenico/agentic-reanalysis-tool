"""
Per-run reanalysis: Project 1808 -- Using social norms to decrease energy use in public housing.

Implements the confirmatory analysis plan (Aug 2018 letters, NYCHA):
  * Primary RQ1: ITT of feedback letter(s) on average daily energy use in the
    one-week period after expected receipt (Aug 22 - Aug 28, 2018).
  * Primary RQ2: ITT on average daily energy use over the eight-week period
    (Aug 22 - Oct 16, 2018).
  * Secondary (exploratory): by-week window (week 2, Aug 29 - Sep 4, 2018).

Model (plan, "Statistical Models"):
    Y_ib = b0 + b1*T_ib + pi'*Z_ib + alpha_b + e_ib
  Y  : average daily energy use in the outcome period (kWh/day)
  T  : treatment indicator
  Z  : baseline average daily energy use (kWh/day) + missing-baseline indicator
  a_b: block fixed effects (development x bedroom-size group [x missing baseline])
  SE : heteroskedasticity-robust HC2

Run from the run workspace root:  python output/generated_code.py
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)
RAW = os.path.join(RUN_ROOT, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(HERE, "results.json")

# ----------------------------------------------------------------------------
# Period definitions (plan Table 1). Stop is 00:00 on the day AFTER the last
# day of the observation period, so endpoints are inclusive at the boundary.
# ----------------------------------------------------------------------------
PERIODS = {
    "baseline": (pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00")),
    "one_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00")),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00")),
    # secondary exploratory by-week windows
    "week2": (pd.Timestamp("2018-08-29 00:00"), pd.Timestamp("2018-09-05 00:00")),
}
FULL_DAYS = {"baseline": 14.0, "one_week": 7.0, "eight_week": 56.0, "week2": 7.0}

# ----------------------------------------------------------------------------
# Load raw 15-minute data
# ----------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str})
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Data exclusion: drop records flagged as invalid sensor readings (plan:
# "Data Exclusion" / exclusion of malfunctioning-sensor records). They are
# treated as missing and handled by the endpoint/extrapolation procedure.
valid = df[df["is_valid"] == 1].copy()


def period_use(g, t0, t1):
    """Energy use over [t0, t1] for one unit's readings (g already valid-only).

    Endpoints (plan, transformations): first valid reading at/after t0 and last
    valid reading at/before t1.  Y* = cum(t1*) - cum(t0*); T* = t1* - t0* in
    days; extrapolated full-period use Y = Y* * (T / T*) with T* and T in days.
    Average daily energy use = Y / T = Y* / T*.
    Returns (avg_daily, T_star_days, t0_star, t1_star) or (nan, ...) if <2 pts.
    """
    seg = g[(g["reading_datetime"] >= t0) & (g["reading_datetime"] <= t1)]
    if seg.shape[0] < 2:
        return np.nan, np.nan, pd.NaT, pd.NaT
    t0s = seg["reading_datetime"].iloc[0]
    t1s = seg["reading_datetime"].iloc[-1]
    y_star = seg["cumulative_kwh"].iloc[-1] - seg["cumulative_kwh"].iloc[0]
    t_star_days = (t1s - t0s).total_seconds() / 86400.0
    if t_star_days <= 0:
        return np.nan, t_star_days, t0s, t1s
    return y_star / t_star_days, t_star_days, t0s, t1s


# ----------------------------------------------------------------------------
# Aggregate to unit level for every period
# ----------------------------------------------------------------------------
by_unit = {k: None for k in PERIODS}
for name, (t0, t1) in PERIODS.items():
    rows = []
    for apt, g in valid.groupby("apartment_id", sort=True):
        avg, tstar, t0s, t1s = period_use(g, t0, t1)
        rows.append(
            {
                "apartment_id": apt,
                "avg_daily": avg,
                "T_star_days": tstar,
                "t0_star": t0s,
                "t1_star": t1s,
            }
        )
    out = pd.DataFrame(rows).set_index("apartment_id")
    out["T_full_days"] = FULL_DAYS[name]
    # Analytic-sample rule: keep units with >= 75% coverage of the period.
    out["keep_75"] = out["T_star_days"] >= 0.75 * out["T_full_days"]
    by_unit[name] = out

# Unit-level static covariates (constant within unit in the raw data).
static = (
    df.groupby("apartment_id")
    .agg(development=("development", "first"), treatment=("treatment", "first"),
         bedrooms=("bedrooms", "first"))
    .reset_index()
)
static = static.set_index("apartment_id")


def bedroom_block(b):
    b = str(b).strip().upper()
    if b == "EF":
        blk = 1
    else:
        blk = int(b)
    if blk in (0, 1, 2, 3):  # efficiency(0/EF), studio(02), 1-bed(03)
        return 1
    if blk == 4:  # 2 bedroom
        return 2
    if blk == 5:  # 3 bedroom
        return 3
    if blk in (6, 7):  # 4 / 5 bedroom
        return 4
    raise ValueError(f"unexpected bedrooms value: {b!r}")


static["bedroom_block"] = static["bedrooms"].map(bedroom_block)

# Baseline missing / imputation indicator.
# Plan: baseline energy is imputed (same-size/same-building mean) when a unit is
# missing baseline energy data; the indicator flags imputed baseline energy.
# In this dataset no unit (and no calendar day) is wholly missing baseline data,
# so no unit required imputation -> indicator is 0 for all units.  It is built
# explicitly and dropped from the model as constant (see DECISIONS.md).
static["baseline_imputed_indicator"] = 0

# Block = development x bedroom-size group x missing-baseline indicator.
static["block"] = (
    static["development"].astype(str)
    + "_"
    + static["bedroom_block"].astype(str)
    + "_"
    + static["baseline_imputed_indicator"].astype(str)
)


def fit_estimand(period_name, label, est_type):
    use = by_unit[period_name].join(static, how="inner")
    use = use[use["keep_75"] & use["avg_daily"].notna()].copy()
    use["baseline_avg_daily"] = by_unit["baseline"].reindex(use.index)["avg_daily"]
    model_df = use.dropna(subset=["avg_daily", "baseline_avg_daily", "treatment"]).copy()

    # Drop any covariate / block that is constant after filtering (pitfall guard).
    covars = ["treatment", "baseline_avg_daily"]
    if model_df["baseline_imputed_indicator"].nunique() > 1:
        covars.append("baseline_imputed_indicator")
    block_counts = model_df["block"].value_counts()
    model_df["block"] = model_df["block"].where(
        model_df["block"].isin(block_counts[block_counts >= 1].index)
    )

    formula = "avg_daily ~ " + " + ".join(covars) + " + C(block)"
    model = smf.ols(formula, data=model_df).fit(cov_type="HC2")

    est = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    pval = float(model.pvalues["treatment"])
    ci = model.conf_int().loc["treatment"]
    ci = [float(ci[0]), float(ci[1])]

    # Percent of baseline mean (for the plan's 2.5% cost-effectiveness benchmark)
    base_mean = float(model_df["baseline_avg_daily"].mean())
    ctrl_mean = float(model_df.loc[model_df["treatment"] == 0, "avg_daily"].mean())
    pct_of_control = 100.0 * est / ctrl_mean if ctrl_mean else float("nan")

    summary = (
        f"OLS, avg daily energy use (kWh/day) ~ treatment + baseline_avg_daily"
        + (" + baseline_imputed_indicator" if "baseline_imputed_indicator" in covars else "")
        + " + block fixed effects (development x bedroom-size group"
        + (" x baseline-missing" if model_df["baseline_imputed_indicator"].nunique() > 1 else "")
        + "); HC2 robust SE. "
        f"Block FE levels={model_df['block'].nunique()}; "
        f"control mean={ctrl_mean:.4f} kWh/day; baseline mean={base_mean:.4f} kWh/day; "
        f"effect as % of control mean={pct_of_control:.2f}%; "
        f"R2={model.rsquared:.4f}."
    )

    result = {
        "outcome": f"average daily energy use ({period_name})",
        "estimate": round(est, 6),
        "standard_error": round(se, 6),
        "p_value": pval,
        "n_analytic": int(model_df.shape[0]),
        "confidence_interval": [round(ci[0], 6), round(ci[1], 6)],
        "model_summary": summary,
        "estimand": est_type,
        "decision_notes": (
            "ITT effect of letter assignment on average daily energy use (kWh/day). "
            "Energy computed from cumulative 15-min WEM odometer readings using the "
            "plan's endpoint/extrapolation procedure; HC2 robust SE; baseline energy "
            "and missing-baseline indicator included as covariates; block FE = "
            "development x bedroom-size group. See work/DECISIONS.md."
        ),
    }
    return result


results = [
    fit_estimand("one_week", "one-week", "Primary RQ1: ITT on avg daily energy use, Aug 22-28 2018"),
    fit_estimand("eight_week", "eight-week", "Primary RQ2: ITT on avg daily energy use, Aug 22-Oct 16 2018"),
    fit_estimand("week2", "week2", "Secondary (exploratory): ITT on avg daily energy use, week 2 (Aug 29-Sep 4 2018)"),
]

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
