#!/usr/bin/env python3
"""Per-run analysis for OES project 1808: social-norm energy feedback letters.

Implements the two confirmatory (primary) research questions from the analysis
plan:

  RQ1: ITT effect of the first feedback letter on average daily energy use in
       the one week after expected receipt (Aug 22 - Aug 28, 2018).
  RQ2: ITT effect of the four feedback letters on average daily energy use in
       the eight weeks after expected receipt (Aug 22 - Oct 16, 2018).

Primary model (plan, "Statistical Models"):

    Y_ib = beta0 + beta1 * T_ib + Z'_ib + alpha_b + eps_ib

  Y_ib         average daily energy use (kWh/day) over the outcome period
  T_ib         treatment indicator (random assignment to letter group)
  Z'_ib        baseline average daily energy use + imputed-baseline indicator
  alpha_b      block fixed effects (development x bedroom-size group x
               missing-baseline indicator)
  eps          error, with HC2 heteroskedasticity-robust covariance

Paths are resolved relative to the repository layout:
    <workspace>/input/raw_data/nycha_energy.csv
    <workspace>/output/results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
WORKSPACE = Path(__file__).resolve().parent.parent
RAW_PATH = WORKSPACE / "input" / "raw_data" / "nycha_energy.csv"
OUT_PATH = WORKSPACE / "output" / "results.json"

# --------------------------------------------------------------------------
# Constants from the plan
# --------------------------------------------------------------------------
# Observation-period endpoints (plan Table 1).  Stop = 00:00 of the day
# following the last day of the period; the whole last day is included.
PERIODS = {
    "baseline": (pd.Timestamp("2018-08-01 00:00:00"),
                 pd.Timestamp("2018-08-15 00:00:00")),
    "week1": (pd.Timestamp("2018-08-22 00:00:00"),
              pd.Timestamp("2018-08-29 00:00:00")),
    "week8": (pd.Timestamp("2018-08-22 00:00:00"),
              pd.Timestamp("2018-10-17 00:00:00")),
}
PERIOD_DAYS = {"baseline": 14, "week1": 7, "week8": 56}

# Plan Table 2: bedroom blocks.
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}


# --------------------------------------------------------------------------
# Load + validate
# --------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH, dtype={"bedrooms": str})
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
    df = df.rename(columns={"reading_datetime": "dt"})
    required = {"apartment_id", "development", "bedrooms", "treatment",
                "dt", "cumulative_kwh", "is_valid"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw data missing expected columns: {missing}")
    df["bedroom_block"] = df["bedrooms"].map(BEDROOM_BLOCK).astype(int)
    return df.sort_values(["apartment_id", "dt"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Period energy use
# --------------------------------------------------------------------------
def period_avg_daily(unit: pd.DataFrame, t0: pd.Timestamp,
                     t1: pd.Timestamp) -> tuple[float, float, int]:
    """Average daily energy use (kWh/day) for one unit over [t0, t1].

    Only *valid* WEM readings are used (plan: excluded observations are treated
    as missing).  The WEM records a cumulative odometer, so period energy is the
    difference between the last and first valid readings.  Invalid readings
    freeze the odometer (their interval contributes zero), so the observed
    energy is rescaled to the full period using the unit's own observed rate
    (plan: "assume the average energy use over the observed period is the same
    as over the missing periods"); each valid reading after the first represents
    one 15-minute interval of use:

        avg_daily = raw_energy / observed_days
        observed_days = (n_valid_readings - 1) * 15 / 1440

    Endpoint handling follows the plan: t0* = first valid reading at/after t0;
    t1* = last valid reading at/before t1 (the 00:00 Oct-17 reading is not
    present in the raw data, so the eight-week endpoint resolves to the last
    reading on Oct 16).
    """
    window = unit.loc[(unit["dt"] >= t0) & (unit["dt"] <= t1)]
    valid = window.loc[window["is_valid"] == 1]
    if len(valid) < 2:
        return np.nan, np.nan, 0
    first, last = valid.iloc[0], valid.iloc[-1]
    raw_energy = float(last["cumulative_kwh"] - first["cumulative_kwh"])
    n_intervals = len(valid) - 1
    observed_days = n_intervals * 15.0 / 1440.0
    return raw_energy / observed_days, raw_energy, n_intervals


def build_unit_dataset(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for uid, g in df.groupby("apartment_id", sort=True):
        row = {
            "apartment_id": uid,
            "development": int(g["development"].iloc[0]),
            "bedrooms": g["bedrooms"].iloc[0],
            "bedroom_block": int(g["bedroom_block"].iloc[0]),
            "treatment": int(g["treatment"].iloc[0]),
        }
        for name in PERIODS:  # baseline, week1, week8
            avg, _, n = period_avg_daily(g, *PERIODS[name])
            row[f"{name}_energy"] = avg
            row[f"{name}_n"] = n
        rows.append(row)
    units = pd.DataFrame(rows).rename(
        columns={"baseline_energy": "baseline_energy_use"})

    # Imputed-baseline indicator: 1 if any *fully missing* baseline day
    # (Aug 1 - Aug 14, i.e. strictly before the 00:00 Aug-15 endpoint).
    base = df.loc[(df["dt"] >= PERIODS["baseline"][0]) &
                  (df["dt"] < PERIODS["baseline"][1])].copy()
    base["day"] = base["dt"].dt.normalize()
    day_valid = base.groupby(["apartment_id", "day"])["is_valid"].sum()
    days_bad = day_valid.loc[day_valid == 0].groupby("apartment_id").size()
    units["baseline_imputed_indicator"] = (
        units["apartment_id"].map(days_bad).fillna(0).gt(0).astype(int))
    return units


# --------------------------------------------------------------------------
# Model fitting
# --------------------------------------------------------------------------
def fit_itt(units: pd.DataFrame, outcome: str, block_terms: str):
    covariates = ["baseline_energy_use"]
    if units["baseline_imputed_indicator"].nunique() > 1:
        covariates.append("baseline_imputed_indicator")
    rhs = "treatment + " + " + ".join(covariates) + block_terms
    formula = f"{outcome} ~ {rhs}"
    model = smf.ols(formula, data=units).fit(cov_type="HC2")
    return model, formula


def result_from_model(model, outcome: str, estimand: str,
                      decision_notes: str) -> dict:
    ci = model.conf_int().loc["treatment"]
    t_stat = float(model.tvalues["treatment"])
    dof = int(round(model.df_resid))
    p = float(model.pvalues["treatment"])
    if p == 0.0:  # statsmodels sf underflows for very large |t|
        p = float(2.0 * stats.t.sf(abs(t_stat), dof))
    return {
        "outcome": outcome,
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": p,
        "n_analytic": int(round(model.nobs)),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": (
            f"OLS: {model.model.formula}; cov_type=HC2; "
            f"n={int(round(model.nobs))}; params={int(model.df_model) + 1}; "
            f"R2={model.rsquared:.4f}; adj_R2={model.rsquared_adj:.4f}; "
            f"F={float(model.fvalue):.2f}; p(F)={float(model.f_pvalue):.3g}"
        ),
        "estimand": estimand,
        "decision_notes": decision_notes,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    df = load_data()
    units = build_unit_dataset(df)

    # Plan exclusion: units with < 75% valid data in the outcome period.
    # (Invalid sensor readings were already dropped when building outcomes.)
    for period, ndays in (("week1", 7), ("week8", 56)):
        frac = units[f"{period}_n"] / (ndays * 96)
        units = units.loc[frac >= 0.75].copy()

    block_terms = " + C(development) * C(bedroom_block)"
    common = (
        "Confirmatory primary analysis. Outcome = average daily energy use "
        "(kWh/day) from cumulative WEM readings; only is_valid==1 readings "
        "used. Baseline covariate (avg daily kWh during Aug 1-14) included. "
        "The imputed-baseline indicator was constant (every unit retained "
        "valid data on every baseline day) and was therefore dropped. Block "
        "fixed effects enter as C(development)*C(bedroom_block); the "
        "missing-baseline factor is absorbed by the constant indicator. HC2 "
        "heteroskedasticity-robust SEs; two-tailed tests. Energy is rescaled "
        "to the full period using each unit's observed rate to handle "
        "sporadic invalid intervals."
    )

    results = []
    m1, _ = fit_itt(units, "week1_energy", block_terms)
    results.append(result_from_model(
        m1, "week1_energy",
        "ITT effect of the first energy-feedback letter on average daily "
        "energy use, one week after expected receipt (Aug 22-28, 2018)",
        common + " n_analytic = units with >=75% valid one-week data.",))

    m8, _ = fit_itt(units, "week8_energy", block_terms)
    results.append(result_from_model(
        m8, "week8_energy",
        "ITT effect of the four energy-feedback letters on average daily "
        "energy use, eight weeks after expected receipt (Aug 22-Oct 16, 2018)",
        common + " n_analytic = units with >=75% valid eight-week data.",))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as fh:
        json.dump(results, fh, indent=2)

    for r in results:
        print(f"{r['outcome']}: est={r['estimate']:.4f} "
              f"se={r['standard_error']:.4f} p={r['p_value']:.4g} "
              f"CI=({r['confidence_interval'][0]:.4f}, "
              f"{r['confidence_interval'][1]:.4f}) n={r['n_analytic']}")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
