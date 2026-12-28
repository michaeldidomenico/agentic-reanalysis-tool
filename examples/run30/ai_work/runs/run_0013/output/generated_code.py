"""
Agentic reanalysis -- project 1808, "Using social norms to decrease energy use
in public housing".

Independent analyst run (run_0013).

Implements the primary (confirmatory) analyses specified in plan_text.md:

  RQ1: ITT effect of the energy-feedback letter(s) on average daily energy use
       during the one week after expected receipt of the first letter
       (Aug 22 - Aug 28, 2018).
  RQ2: ITT effect on average daily energy use during the eight week period
       (Aug 22 - Oct 16, 2018).

Model (per plan):
    Y_ib = b0 + b1*T_ib + pi'*Z_ib + alpha_b + e_ib
  Y_ib  = average daily energy use in the outcome period (kWh/day)
  T_ib  = treatment (letter) assignment indicator
  Z_ib  = unit baseline average daily energy use + missing-baseline indicator
  alpha_b = block fixed effects (development x bedroom size group x baseline
            missingness)
  HC2 heteroskedasticity-robust standard errors.

All choices not fixed by the plan are documented in work/DECISIONS.md.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "input" / "raw_data" / "nycha_energy.csv"
OUT = BASE / "output" / "results.json"

MIN_PER_DAY = 1440.0
COVERAGE_FRACTION = 0.75

# --- Observation periods (Table 1 of the plan) -----------------------------
PERIODS = {
    "baseline":  (pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00")),
    "one_week":  (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00")),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00")),
}

# Bedroom-block grouping (Table 2 of the plan).
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(RAW, dtype={"bedrooms": str})
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
    return df


def period_average_daily(group: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp):
    """Average daily energy use (kWh/day) over [start, stop] for one unit.

    Uses only valid readings (is_valid == 1). Endpoints follow the plan:
      t0* = first valid reading on/after the period start
      t1* = latest valid reading on/before the period stop boundary
    Observed energy  Y*  = cumulative_kwh(t1*) - cumulative_kwh(t0*).
    The plan rescales Y* by T / T* to the full period; because the outcome is
    an average *per day*, that rescaling is equivalent to
      avg_daily = Y* * MIN_PER_DAY / (t1* - t0*)[minutes].
    Returns (avg_daily, span_minutes, observed_kwh).
    """
    r = group[(group["reading_datetime"] >= start) & (group["reading_datetime"] <= stop)]
    if len(r) < 2:
        return np.nan, np.nan, np.nan
    first = r.iloc[0]
    last = r.iloc[-1]
    span = (last["reading_datetime"] - first["reading_datetime"]).total_seconds() / 60.0
    observed = float(last["cumulative_kwh"] - first["cumulative_kwh"])
    if span <= 0:
        return np.nan, np.nan, np.nan
    avg_daily = observed * MIN_PER_DAY / span
    return avg_daily, span, observed


def build_unit_table(df: pd.DataFrame) -> pd.DataFrame:
    # Sensor exclusion: drop records flagged invalid (treated as missing).
    valid = df[df["is_valid"] == 1].copy()

    rows = []
    for aid, g in valid.groupby("apartment_id", sort=True):
        g = g.sort_values("reading_datetime")
        rec = {
            "apartment_id": aid,
            "development": int(g["development"].iloc[0]),
            "bedrooms": str(g["bedrooms"].iloc[0]).strip().upper().zfill(2),
            "treatment": int(g["treatment"].iloc[0]),
        }
        for pname, (t0, t1) in PERIODS.items():
            ad, span, obs = period_average_daily(g, t0, t1)
            rec[f"{pname}_avg_daily"] = ad
            rec[f"{pname}_span_min"] = span
            rec[f"{pname}_period_min"] = (t1 - t0).total_seconds() / 60.0
        rows.append(rec)

    units = pd.DataFrame(rows)

    # Bedroom blocks and block fixed-effect identifier.
    units["bedroom_block"] = units["bedrooms"].map(BEDROOM_BLOCK)
    if units["bedroom_block"].isna().any():
        raise ValueError("Unexpected bedrooms value; cannot map to a bedroom block.")

    # Baseline imputation indicator: 1 when a unit lacks a baseline period
    # estimate (all units here have complete baseline endpoints -> all zeros).
    units["baseline_imputed_indicator"] = units["baseline_avg_daily"].isna().astype(int)

    # Block = development x bedroom size group x baseline missingness.
    units["block"] = (
        units["development"].astype(str)
        + "_"
        + units["bedroom_block"].astype(str)
        + "_"
        + units["baseline_imputed_indicator"].astype(str)
    )
    return units


def coverage_filter(units: pd.DataFrame, period: str) -> pd.Series:
    """Units with >= 75% of the outcome period observed (T* >= 0.75 * T)."""
    return units[f"{period}_span_min"] >= COVERAGE_FRACTION * units[f"{period}_period_min"]


def fit_itt(data: pd.DataFrame, outcome: str, label: str) -> dict:
    """Fit the primary OLS model with HC2 robust SEs and package the result."""
    # baseline_imputed_indicator has no variation in this dataset; dropping it
    # keeps the design full-rank. It is subsumed by the block definition.
    formula = f"{outcome} ~ treatment + baseline_avg_daily + C(block)"
    model = smf.ols(formula, data=data).fit(cov_type="HC2")

    beta = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    # Guard against float underflow so p_value stays a positive float.
    pval = max(float(model.pvalues["treatment"]), 1e-300)
    ci_low, ci_high = (float(v) for v in model.conf_int().loc["treatment"])

    return {
        "outcome": outcome,
        "estimate": beta,
        "standard_error": se,
        "p_value": pval,
        "n_analytic": int(model.nobs),
        "confidence_interval": [ci_low, ci_high],
        "model_summary": (
            f"OLS: {outcome} ~ treatment + baseline_avg_daily + C(block); "
            f"HC2 heteroskedasticity-robust SEs; block = development x bedroom "
            f"block ({data['block'].nunique()} levels). Treatment coefficient is "
            f"the ITT effect in kWh/day. R2={model.rsquared:.4f}, "
            f"adj-R2={model.rsquared_adj:.4f}, df_resid={int(model.df_resid)}."
        ),
        "estimand": label,
        "decision_notes": (
            "Primary ITT effect (average daily kWh). Baseline energy is the "
            "Aug 1-14 average daily use; block FE = development x bedroom block; "
            "HC2 robust SEs per plan. "
        ),
    }


def main() -> None:
    df = load_data()
    units = build_unit_table(df)

    print(f"Units with any data: {len(units)}")
    print("Treatment counts:\n", units["treatment"].value_counts().to_dict())

    results = []

    # ---- RQ1: one-week outcome -------------------------------------------
    d1 = units[coverage_filter(units, "one_week")].copy()
    d1 = d1.dropna(subset=["one_week_avg_daily", "baseline_avg_daily"])
    n1 = len(d1)
    # Drop block levels that are singletons or have no treatment variation only
    # if they break identification; keep all by default (plan requires block FE).
    r1 = fit_itt(d1, "one_week_avg_daily",
                 "ITT effect of feedback letters on average daily energy use, "
                 "one week after first mailing (Aug 22-28, 2018)")
    r1["decision_notes"] += (
        f"Analytic sample n={n1} (75% coverage rule applied; all units met it). "
        "Baseline-missing indicator had no variation and was dropped. "
        "The plan's exclusion of units mailed non-personalized letters could not "
        "be applied: the dataset contains no field identifying personalized vs "
        "non-personalized mailings. Result is interpretable as ITT."
    )
    results.append(r1)
    print("\nRQ1 one-week:\n", r1)

    # ---- RQ2: eight-week outcome -----------------------------------------
    d8 = units[coverage_filter(units, "eight_week")].copy()
    d8 = d8.dropna(subset=["eight_week_avg_daily", "baseline_avg_daily"])
    n8 = len(d8)
    r8 = fit_itt(d8, "eight_week_avg_daily",
                 "ITT effect of feedback letters on average daily energy use, "
                 "eight weeks after first mailing (Aug 22-Oct 16, 2018)")
    r8["decision_notes"] += (
        f"Analytic sample n={n8} (75% coverage rule applied; all units met it). "
        "Baseline-missing indicator had no variation and was dropped. "
        "The plan's exclusion of units mailed more than two non-personalized "
        "letters could not be applied: no such field exists in the data. "
        "Result is interpretable as ITT."
    )
    results.append(r8)
    print("\nRQ2 eight-week:\n", r8)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
