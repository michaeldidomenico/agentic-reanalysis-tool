"""
Per-run reanalysis -- Project 1808: Using social norms to decrease energy use in public housing.

Independent analyst implementation of the pre-registered analysis plan (see
work/DECISIONS.md for every choice not fixed by the plan).

Data: 15-minute cumulative kWh ("odometer") readings from Wireless Energy Modules
(WEMs), unit level, in input/raw_data/nycha_energy.csv.

Pipeline
--------
1. Read raw interval data; coerce `bedrooms` to string (raw file stores '03','04','EF',...).
2. Drop invalid sensor readings (is_valid == 0); these are treated as missing.
3. Per unit and period, compute cumulative energy use from endpoints (plan rule):
       t0* = first valid reading at/after period start (00:00 of first day)
       t1* = last valid reading at/before period end   (00:00 of day after last day)
       T*  = (t1* - t0*) in minutes;  T = full period length in minutes
       Y*  = kWh(t1*) - kWh(t0*);  Y = Y* * (T / T*)   (scale span to full period)
       avg daily energy use = Y / days_in_period
4. Baseline covariate = baseline-period average daily energy use, same derivation.
5. Apply the plan's >=75% coverage inclusion rule (T*/T >= 0.75) for each outcome period.
6. Fit the plan's primary OLS model with HC2 heteroskedasticity-robust SEs:
       Y_i = b0 + b1*treat_i + pi' Z_i + alpha_b + e_i
   Z = [baseline avg daily energy use, baseline-missing indicator];
   alpha_b = block fixed effects (development x bedroom-size group, plan Table 2).
7. Write output/results.json.

Reported estimands: the two pre-registered primaries (one-week, eight-week) plus two
plan-anticipated secondary / exploratory short-period estimands (week 2; weeks 2-8).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
RAW = WORKSPACE / "input" / "raw_data" / "nycha_energy.csv"
OUT = WORKSPACE / "output" / "results.json"

# name: (start, stop boundary, days).  Boundary = 00:00 of the day after the last day.
PERIODS = {
    "baseline":   ("2018-08-01 00:00", "2018-08-15 00:00", 14),
    "one_week":   ("2018-08-22 00:00", "2018-08-29 00:00", 7),
    "eight_week": ("2018-08-22 00:00", "2018-10-17 00:00", 56),
    "week_2":     ("2018-08-29 00:00", "2018-09-05 00:00", 7),
    "weeks_2_8":  ("2018-08-29 00:00", "2018-10-17 00:00", 49),
}

# Plan Table 2 bedroom blocks.
BEDROOM_BLOCK = {"EF": "1", "02": "1", "03": "1", "04": "2", "05": "3", "06": "4", "07": "4"}


def period_energy(unit_valid, start, stop, days):
    """(total_kwh_scaled, coverage_ratio, avg_daily_kwh) for one unit/period."""
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    at_or_after = unit_valid[unit_valid["dt"] >= start]
    at_or_before = unit_valid[unit_valid["dt"] <= stop]
    if len(at_or_after) == 0 or len(at_or_before) == 0:
        return np.nan, np.nan, np.nan

    t0 = at_or_after.iloc[0]      # first valid reading at/after period start
    t1 = at_or_before.iloc[-1]    # last valid reading at/before period end
    tstar = (t1["dt"] - t0["dt"]).total_seconds() / 60.0
    if tstar <= 0:
        return np.nan, np.nan, np.nan

    t_full = days * 24 * 60
    y_star = t1["cumulative_kwh"] - t0["cumulative_kwh"]
    y_total = y_star * (t_full / tstar)
    return y_total, tstar / t_full, y_total / days


def build_unit_table():
    df = pd.read_csv(RAW, dtype={"bedrooms": str})
    df["dt"] = pd.to_datetime(df["reading_datetime"])
    df = df[df["is_valid"] == 1].sort_values(["apartment_id", "dt"])

    rows = []
    for apt, g in df.groupby("apartment_id", sort=True):
        r = {"apartment_id": apt}
        for pname, (s, e, d) in PERIODS.items():
            total, cov, avg = period_energy(g, s, e, d)
            r[f"{pname}_kwh"] = total
            r[f"{pname}_coverage"] = cov
            r[f"{pname}_avg"] = avg
        rows.append(r)

    meta = df.groupby("apartment_id").agg(
        development=("development", "first"),
        bedrooms=("bedrooms", "first"),
        treatment=("treatment", "first"),
    )
    table = pd.DataFrame(rows).merge(meta, left_on="apartment_id", right_index=True)

    table["bedroom_block"] = table["bedrooms"].map(BEDROOM_BLOCK)
    table["block"] = table["development"].astype(str) + "_" + table["bedroom_block"]
    # Indicator: baseline endpoints missing, so baseline energy was extrapolated.
    table["baseline_imputed"] = (table["baseline_coverage"] < 0.999999).astype(int)
    table["baseline_avg_daily_kwh"] = table["baseline_avg"]
    return table


def fit_itt(table, outcome_col, period_key, estimand_label, period_desc):
    """Fit the plan primary model for one outcome period."""
    data = table.loc[table[f"{period_key}_coverage"] >= 0.75]
    data = data.dropna(subset=[outcome_col, "baseline_avg_daily_kwh"]).copy()

    formula = (
        f"{outcome_col} ~ treatment + baseline_avg_daily_kwh + baseline_imputed "
        f"+ C(block)"
    )
    model = smf.ols(formula, data=data).fit(cov_type="HC2")

    b = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    tval = float(model.tvalues["treatment"])
    dof = float(model.df_resid)
    # statsmodels p underflows to 0 at these t values; recompute precisely.
    p = float(st.t.sf(abs(tval), dof) * 2.0)
    lo, hi = (float(x) for x in model.conf_int().loc["treatment"])
    n = int(model.nobs)

    if p < 0.01:
        sig = "significant at the 1% level (p < 0.01)"
    elif p < 0.05:
        sig = "significant at the 5% level (p < 0.05)"
    elif p < 0.10:
        sig = "significant at the 10% level (p < 0.10)"
    else:
        sig = "not significant"

    return {
        "outcome": f"average daily energy use (kWh/day) during the {period_desc}",
        "estimate": round(b, 6),
        "standard_error": round(se, 6),
        "p_value": p,
        "n_analytic": n,
        "confidence_interval": [round(lo, 6), round(hi, 6)],
        "model_summary": (
            "OLS ITT regression of average daily energy use on treatment, baseline "
            "average daily energy use, a baseline-missing indicator, and block fixed "
            "effects (development x bedroom-size group); HC2 heteroskedasticity-robust "
            f"standard errors; two-tailed tests. R^2 = {model.rsquared:.4f}; n = {n}. "
            "The treatment coefficient is the ITT effect, in kWh/day."
        ),
        "estimand": estimand_label,
        "decision_notes": (
            "Derived outcome from endpoint cumulative-kWh differences with full-period "
            "scaling Y = Y* x (T/T*); invalid sensor readings treated as missing; units "
            "included only if T*/T >= 0.75. Baseline-missing indicator entered as a "
            "covariate (Z) rather than duplicated inside the block fixed effect, which "
            "would make the design rank-deficient. HC2 robust SEs per plan. "
            f"{sig}; no multiple-comparison adjustment (plan)."
        ),
    }


def main():
    table = build_unit_table()
    results = [
        fit_itt(table, "one_week_avg", "one_week",
                "primary (RQ1): ITT effect on one-week average daily energy use",
                "one-week outcome period (Aug 22-28, 2018)"),
        fit_itt(table, "eight_week_avg", "eight_week",
                "primary (RQ2): ITT effect on eight-week average daily energy use",
                "eight-week outcome period (Aug 22 - Oct 16, 2018)"),
        fit_itt(table, "week_2_avg", "week_2",
                "secondary: ITT effect on week-2 average daily energy use",
                "week-2 sub-period (Aug 29 - Sep 4, 2018)"),
        fit_itt(table, "weeks_2_8_avg", "weeks_2_8",
                "secondary: ITT effect on average daily energy use over weeks 2-8",
                "weeks 2-8 (Aug 29 - Oct 16, 2018)"),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=2)

    for r in results:
        print(f"{r['estimand']:60s} b={r['estimate']:+.4f} "
              f"se={r['standard_error']:.4f} p={r['p_value']:.3g} n={r['n_analytic']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
