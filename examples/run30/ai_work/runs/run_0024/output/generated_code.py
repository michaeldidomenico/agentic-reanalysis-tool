"""
Per-run reanalysis: OES project 1808 -- "Using social norms to decrease energy
use in public housing" (NYCHA energy-feedback letters).

Implements the planned primary model (ITT of letter assignment on average daily
energy use) for the one-week and eight-week outcome periods, using HC2
heteroskedasticity-robust standard errors.

Data: input/raw_data/nycha_energy.csv
    15-minute cumulative kWh readings by apartment (WEM odometer readings).

Author: independent analyst (run_0024).  See work/DECISIONS.md for the complete
list of recorded methodological choices.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf

# --------------------------------------------------------------------------- #
# Paths (relative to this script -> workspace root)
# --------------------------------------------------------------------------- #
WORKSPACE = Path(__file__).resolve().parents[1]
RAW = WORKSPACE / "input" / "raw_data" / "nycha_energy.csv"
OUT = WORKSPACE / "output" / "results.json"

MINUTES_PER_DAY = 1440.0

# Planned observation periods (HH:MM on day), from plan Table 1.
PERIODS = {
    "one_week": (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-08-29")),
    "eight_week": (pd.Timestamp("2018-08-22"), pd.Timestamp("2018-10-17")),
}
BASELINE = (pd.Timestamp("2018-08-01"), pd.Timestamp("2018-08-15"))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def bedroom_block(code):
    """Plan Table 2: map raw bedroom codes to the four randomization blocks."""
    code = str(code).strip()
    if code in ("EF", "02", "03"):   # efficiency; studio; 1 bedroom
        return 1
    if code == "04":                 # 2 bedroom
        return 2
    if code == "05":                 # 3 bedroom
        return 3
    if code in ("06", "07"):         # 4 bedroom; 5 bedroom
        return 4
    return np.nan


def period_average_daily(wide, t0, t1):
    """Average daily kWh over [t0, t1) using the plan's endpoint rule.

    For each unit the first valid reading at/after t0 (t0*) and the last valid
    reading at/before t1 (t1*) are used.  Total observed energy is
    Y* = kWh(t1*) - kWh(t0*) over span T*; the period total is extrapolated to
    Y = Y* * (T / T*), so average daily use = Y* / T* * 1440.
    Returns (avg_daily, observed_span_minutes, span_fraction).
    """
    sub = wide.loc[:, (wide.columns >= t0) & (wide.columns <= t1)]
    arr = sub.values
    valid = ~np.isnan(arr)
    n = arr.shape[1]
    has_any = valid.any(axis=1)
    first = np.argmax(valid, axis=1)
    last = n - 1 - np.argmax(valid[:, ::-1], axis=1)
    times = sub.columns.values
    rows = np.arange(arr.shape[0])
    y_star = arr[rows, last] - arr[rows, first]
    t_star = (times[last] - times[first]) / np.timedelta64(1, "m")
    t_star = np.where(has_any, t_star, np.nan)
    y_star = np.where(has_any, y_star, np.nan)
    avg = y_star / t_star * MINUTES_PER_DAY
    span_days = (t1 - t0).total_seconds() / 86400.0
    frac = t_star / (span_days * MINUTES_PER_DAY)
    return (pd.Series(avg, index=wide.index),
            pd.Series(t_star, index=wide.index),
            pd.Series(frac, index=wide.index))


def baseline_covariate(wide, units):
    """Plan-based baseline average daily energy + imputation indicator.

    For each of the 14 baseline days a unit's daily energy is
    kWh(next 00:00) - kWh(day 00:00).  A day is missing when either bounding
    reading is invalid.  Missing days are imputed with the mean daily energy of
    same-size units in the same development (no building identifier exists, so
    development is used as the building proxy; falls back to bedroom block,
    then overall mean).  The indicator is 1 if any day was imputed.
    """
    start = BASELINE[0]
    ndays = int((BASELINE[1] - BASELINE[0]).days)   # 14
    day_cols = []
    mat = np.full((len(wide), ndays), np.nan)
    for d in range(ndays):
        s = start + pd.Timedelta(days=d)
        e = s + pd.Timedelta(days=1)
        sv = wide[s].values if s in wide.columns else np.full(len(wide), np.nan)
        ev = wide[e].values if e in wide.columns else np.full(len(wide), np.nan)
        mat[:, d] = ev - sv
        day_cols.append(f"day_{d + 1}")
    daily = pd.DataFrame(mat, index=wide.index, columns=day_cols)

    # Same-size (bedrooms) units in the same development.
    cell_key = units["development"].astype(str) + "_" + units["bedrooms"].astype(str)
    block_key = units["development"].astype(str) + "_" + units["bedroom_block"].astype(str)
    missing = daily.isna()
    for c in day_cols:
        same = daily[c].groupby(cell_key).transform("mean")
        same_block = daily[c].groupby(block_key).transform("mean")
        daily[c] = daily[c].fillna(same).fillna(same_block).fillna(daily[c].mean())

    baseline_avg = daily[day_cols].mean(axis=1)
    indicator = (missing.sum(axis=1) > 0).astype(int)
    return baseline_avg, indicator, missing.sum(axis=1)


# --------------------------------------------------------------------------- #
# Load + prepare
# --------------------------------------------------------------------------- #
def main():
    df = pd.read_csv(RAW, dtype={"bedrooms": str}, low_memory=False)
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])

    # Invalid sensor readings are treated as missing (plan: excluded data
    # handled the same as missing data).
    df["kwh_valid"] = np.where(df["is_valid"] == 1, df["cumulative_kwh"], np.nan)

    wide = df.pivot(index="apartment_id", columns="reading_datetime",
                    values="kwh_valid").sort_index(axis=1)

    units = (df.groupby("apartment_id")
               .agg(development=("development", "first"),
                    bedrooms=("bedrooms", "first"),
                    treatment=("treatment", "first")))
    units["bedroom_block"] = units["bedrooms"].map(bedroom_block)
    units["block"] = (units["development"].astype(str) + ":"
                      + units["bedroom_block"].astype(str))

    # ---- Baseline covariate ------------------------------------------------ #
    baseline_avg, baseline_ind, n_missing_days = baseline_covariate(wide, units)
    units["baseline_energy_use"] = baseline_avg
    units["baseline_imputed_indicator"] = baseline_ind

    results = []
    diagnostics = {}

    for name, (t0, t1) in PERIODS.items():
        avg, t_star, frac = period_average_daily(wide, t0, t1)

        # Analytic-sample rule: keep units observed for >= 75% of the period.
        keep = (frac >= 0.75) & frac.notna()
        d = units.copy()
        d["avg_daily_energy"] = avg
        d = d.loc[keep].copy()
        d = d.dropna(subset=["avg_daily_energy", "baseline_energy_use",
                             "bedroom_block"])

        # Treatment must retain both levels.
        assert set(d["treatment"].unique()) == {0, 1}, "treatment collapsed"
        # Drop any block that collapsed to a single level (none expected).
        d = d[d.groupby("block")["treatment"].transform("nunique") >= 1]

        formula = ("avg_daily_energy ~ treatment + baseline_energy_use + "
                   "baseline_imputed_indicator + C(block)")
        model = smf.ols(formula, data=d).fit(cov_type="HC2")
        ci = model.conf_int().loc["treatment"]

        estimate = float(model.params["treatment"])
        se = float(model.bse["treatment"])
        # Two-tailed p from the t-distribution (statsmodels p underflows here).
        df_resid = int(model.df_resid)
        pval = float(2.0 * st.t.sf(abs(estimate / se), df_resid))

        diagnostics[name] = {
            "n_analytic": int(model.nobs),
            "n_excluded_under75pct": int((~keep).sum()),
            "n_treated": int((d["treatment"] == 1).sum()),
            "n_control": int((d["treatment"] == 0).sum()),
            "mean_baseline_daily": float(d["baseline_energy_use"].mean()),
            "mean_outcome_daily": float(d["avg_daily_energy"].mean()),
            "n_imputed_baseline": int(d["baseline_imputed_indicator"].sum()),
            "r_squared": float(model.rsquared),
        }

        label = "one week (Aug 22-28, 2018)" if name == "one_week" \
            else "eight weeks (Aug 22-Oct 16, 2018)"
        results.append({
            "outcome": f"average daily energy use (kWh/day) during the {label}",
            "estimate": estimate,
            "standard_error": se,
            "p_value": pval,
            "n_analytic": int(model.nobs),
            "confidence_interval": [float(ci[0]), float(ci[1])],
            "model_summary": (
                f"OLS ITT: {formula}; vcov=HC2; "
                f"n={int(model.nobs)}, R2={model.rsquared:.4f}; "
                f"block = development x bedroom_block; "
                f"estimate = treatment (letter) coefficient in kWh/day."
            ),
            "estimand": (
                "Intent-to-treat effect of random assignment to the energy-"
                f"feedback letter group on average daily energy use over the {label}"
            ),
            "decision_notes": (
                "Outcome derived from cumulative_kwh 15-min WEM readings via the "
                "plan endpoint rule (first valid reading >= t0, last valid "
                "reading <= t1; extrapolate total by T/T*). Invalid readings "
                "(is_valid==0) treated as missing. Analytic sample requires "
                "observed span >= 75% of the period. Baseline covariate = "
                "imputed-mean of 14 daily baseline values (Aug 1-14); missing "
                "baseline days imputed from same-bedrooms units in the same "
                "development and flagged by baseline_imputed_indicator. "
                "HC2 robust SE per plan. Block FE = randomization block "
                "(development x bedroom size group)."
            ),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps(results, indent=2))
    print("\nDIAGNOSTICS:", json.dumps(diagnostics, indent=2))
    print("\nMissing baseline days per unit distribution:")
    print(n_missing_days.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
