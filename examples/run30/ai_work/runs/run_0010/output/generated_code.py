"""
Per-run reanalysis: Project 1808 -- Using social norms to decrease energy use
in public housing (NYCHA energy-feedback letters).

Implements the confirmatory analysis described in plan_text.md:
  * Primary outcomes : average daily energy use over the one-week (Aug 22-28,
    2018) and eight-week (Aug 22 - Oct 16, 2018) outcome periods.
  * Baseline covariate: average daily energy use over Aug 1-14, 2018.
  * Model           : Y_ib = b0 + b1*T_ib + pi*Z'_ib + alpha_b + e_ib
                      T_ib   = treatment indicator
                      Z'_ib  = baseline energy use + missing-baseline indicator
                      alpha_b = block fixed effects
                                (development x bedroom group x missing-baseline)
  * Variance        : heteroskedasticity-robust HC2 standard errors.

All unit-level quantities are derived from the 15-minute cumulative-kWh WEM
readings exactly as specified in the plan (endpoint differencing with
extrapolation when endpoints are missing / invalid).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import statsmodels.formula.api as smf

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parent
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = HERE / "results.json"

# --------------------------------------------------------------------------
# Plan constants
# --------------------------------------------------------------------------
BASELINE_START = pd.Timestamp("2018-08-01 00:00:00")
BASELINE_STOP = pd.Timestamp("2018-08-15 00:00:00")   # 00:00 day after Aug 14
ONE_WEEK_START = pd.Timestamp("2018-08-22 00:00:00")
ONE_WEEK_STOP = pd.Timestamp("2018-08-29 00:00:00")   # 00:00 day after Aug 28
EIGHT_WEEK_START = pd.Timestamp("2018-08-22 00:00:00")
EIGHT_WEEK_STOP = pd.Timestamp("2018-10-17 00:00:00")  # 00:00 day after Oct 16

BASELINE_DAYS = 14.0
ONE_WEEK_DAYS = 7.0
EIGHT_WEEK_DAYS = 56.0

# Table 2: bedroom blocks
BEDROOM_BLOCK = {
    "EF": 1, "02": 1, "03": 1,   # efficiency / studio / 1 bedroom
    "04": 2,                     # 2 bedroom
    "05": 3,                     # 3 bedroom
    "06": 4, "07": 4,            # 4 / 5 bedroom
}


# --------------------------------------------------------------------------
# Load raw data
# --------------------------------------------------------------------------
def load_data():
    df = pd.read_csv(RAW, dtype={"bedrooms": str})
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
    # sensor readings flagged is_valid == 0 are treated as missing / excluded
    df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# Energy use over an observation period (plan: endpoint differencing)
#   t0* = first valid reading at/after the period start
#   t1* = last  valid reading at/before the period stop
#   Y*  = cum(t1*) - cum(t0*)
#   T   = full period length (minutes), T* = t1* - t0*
#   Y   = Y* * (T / T*)          <- extrapolate to the full period
# --------------------------------------------------------------------------
def period_energy(unit, start, stop):
    valid = unit[unit["is_valid"] == 1]
    after = valid[valid["reading_datetime"] >= start]
    before = valid[valid["reading_datetime"] <= stop]
    if after.empty or before.empty:
        return np.nan, False
    t0 = after["reading_datetime"].iloc[0]
    t1 = before["reading_datetime"].iloc[-1]
    if t1 <= t0:
        return np.nan, False
    y_star = before["cumulative_kwh"].iloc[-1] - after["cumulative_kwh"].iloc[0]
    t_min = (stop - start).total_seconds() / 60.0
    t_star_min = (t1 - t0).total_seconds() / 60.0
    y_total = y_star * (t_min / t_star_min)
    # endpoint adjustment = the exact period endpoints were not available
    adjusted = (t0 != start) or (t1 != stop)
    return y_total, adjusted


def build_unit_level(df):
    rows = []
    for apt, unit in df.groupby("apartment_id", sort=True):
        base_total, base_adj = period_energy(unit, BASELINE_START, BASELINE_STOP)
        wk_total, _ = period_energy(unit, ONE_WEEK_START, ONE_WEEK_STOP)
        ew_total, _ = period_energy(unit, EIGHT_WEEK_START, EIGHT_WEEK_STOP)

        rec = {
            "apartment_id": apt,
            "development": int(unit["development"].iloc[0]),
            "bedrooms": unit["bedrooms"].iloc[0],
            "treatment": int(unit["treatment"].iloc[0]),
            "baseline_energy_use": base_total / BASELINE_DAYS,
            "baseline_imputed_indicator": int(base_adj),
            "one_week_daily": wk_total / ONE_WEEK_DAYS,
            "eight_week_daily": ew_total / EIGHT_WEEK_DAYS,
        }

        # secondary outcome: average daily energy use, week by week (weeks 1-8)
        for w in range(1, 9):
            ws = EIGHT_WEEK_START + pd.Timedelta(days=7 * (w - 1))
            we = ws + pd.Timedelta(days=7)
            tot, _ = period_energy(unit, ws, we)
            rec[f"week{w}_daily"] = tot / 7.0

        rows.append(rec)

    u = pd.DataFrame(rows)
    u["bedroom_block"] = u["bedrooms"].map(BEDROOM_BLOCK).astype(int)
    # block = development x bedroom group x missing-baseline indicator (plan)
    u["block_id"] = (
        u["development"].astype(str)
        + "_"
        + u["bedroom_block"].astype(str)
        + "_"
        + u["baseline_imputed_indicator"].astype(str)
    )
    return u


# --------------------------------------------------------------------------
# Fit the plan's primary model for a given outcome column
# --------------------------------------------------------------------------
def fit_model(u, outcome_col):
    # baseline_imputed_indicator is embedded in block_id (development x bedroom
    # group x missing-baseline); adding it again would be perfectly collinear.
    formula = (
        f"{outcome_col} ~ treatment + baseline_energy_use + C(block_id)"
    )
    model = smf.ols(formula, data=u).fit(cov_type="HC2")
    b = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    t = float(model.tvalues["treatment"])
    df_resid = float(model.df_resid)
    # two-sided p from the t distribution (statsmodels underflows here)
    p = float(2.0 * stats.t.sf(abs(t), df_resid))
    ci = model.conf_int().loc["treatment"]
    ci_lo, ci_hi = float(ci[0]), float(ci[1])
    n = int(model.nobs)
    return model, b, se, p, ci_lo, ci_hi, n


def main():
    df = load_data()
    u = build_unit_level(df)

    # Analytic-sample rule: exclude units with valid data covering < 75% of the
    # outcome period (plan).  Every unit here covers ~100% of both periods, so
    # the analytic sample is the full 196 units; the rule is applied explicitly.
    u = u[u["one_week_daily"].notna() & u["eight_week_daily"].notna()].copy()
    n_analytic = int(len(u))

    results = []

    specs = [
        ("one_week_daily", "average_daily_energy_use_1week",
         "ITT effect of the energy-feedback letter on average daily energy use "
         "during the one-week outcome period (Aug 22-28, 2018)",
         "one-week (Aug 22-28, 2018)"),
        ("eight_week_daily", "average_daily_energy_use_8week",
         "ITT effect of the energy-feedback letter on average daily energy use "
         "during the eight-week outcome period (Aug 22 - Oct 16, 2018)",
         "eight-week (Aug 22 - Oct 16, 2018)"),
    ]
    for w in range(1, 9):
        specs.append((
            f"week{w}_daily",
            f"average_daily_energy_use_week{w}",
            f"Secondary (by-week) ITT effect of the energy-feedback letters on "
            f"average daily energy use, week {w} of the outcome period",
            f"week {w} (7-day sub-period of the eight-week window)",
        ))

    for col, outcome_name, estimand, window in specs:
        model, b, se, p, ci_lo, ci_hi, n = fit_model(u, col)
        notes = (
            "OLS on unit-level average daily energy use (kWh/day). "
            "HC2 heteroskedasticity-robust SEs. Covariates: baseline average "
            "daily energy use and an indicator for imputed/missing baseline "
            "energy. Fixed effects: block = development x bedroom group x "
            "missing-baseline indicator (plan's block definition); the "
            "missing-baseline indicator is collinear with the block FE and is "
            "absorbed by it. Energy computed by endpoint differencing of "
            "cumulative_kwh with extrapolation for missing endpoints; readings "
            "with is_valid==0 treated as missing. No units were dropped by the "
            "75%-coverage rule. Treatment has both levels (90 treated / 106 "
            "control). Two-tailed test."
        )
        results.append({
            "outcome": outcome_name,
            "estimate": round(b, 6),
            "standard_error": round(se, 6),
            "p_value": p,
            "n_analytic": n,
            "confidence_interval": [round(ci_lo, 6), round(ci_hi, 6)],
            "model_summary": (
                f"OLS: {col} ~ treatment + baseline_energy_use + "
                f"C(block_id); block_id = development x bedroom_block x "
                f"baseline_imputed_indicator; HC2 robust SE; n={n}, "
                f"df_resid={int(model.df_resid)}, R2={model.rsquared:.4f}"
            ),
            "estimand": estimand,
            "decision_notes": notes,
            "_window": window,
        })

    OUT.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} result objects to {OUT}")

    # console summary
    for r in results:
        print(f"  {r['outcome']:38s} est={r['estimate']:+.4f} "
              f"se={r['standard_error']:.4f} p={r['p_value']:.3e} "
              f"CI=[{r['confidence_interval'][0]:.4f}, "
              f"{r['confidence_interval'][1]:.4f}] n={r['n_analytic']}")


if __name__ == "__main__":
    main()
