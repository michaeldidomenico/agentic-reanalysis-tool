"""
Per-run reanalysis: OES project 1808 -- "Using social norms to decrease energy use
in public housing" (NYCHA).

Primary estimands (plan Section "Statistical Models"):
  RQ1  ITT effect of the first energy-feedback letter on average daily energy use
       over the one-week outcome period (2018-08-22 .. 2018-08-28).
  RQ2  ITT effect of the four energy-feedback letters on average daily energy use
       over the eight-week outcome period (2018-08-22 .. 2018-10-16).

Primary model (verbatim structure from the plan):
    Y_ib = b0 + b1*T_ib + pi*Z_ib + alpha_b + eps_ib
where
    Y_ib      = average daily energy use (kWh/day) over the outcome period,
    T_ib      = treatment assignment indicator,
    Z_ib      = baseline average daily energy use (+ missing-baseline indicator),
    alpha_b   = block fixed effects = development x bedroom-size group x
                missing-baseline-energy-use,
    HC2 heteroskedasticity-robust standard errors, two-tailed tests.

All methodological decisions that the plan leaves ambiguous are documented in
work/DECISIONS.md and repeated in each result's `decision_notes`.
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
RUN_DIR = Path(__file__).resolve().parents[1]
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = RUN_DIR / "output" / "results.json"

# Observation-period endpoints (plan Table 1).  t0 = 00:00 first day,
# t1 = 00:00 on the day *following* the last day.
PERIODS = {
    "baseline": (pd.Timestamp("2018-08-01 00:00:00"), pd.Timestamp("2018-08-15 00:00:00"), 14),
    "one_week": (pd.Timestamp("2018-08-22 00:00:00"), pd.Timestamp("2018-08-29 00:00:00"), 7),
    "eight_week": (pd.Timestamp("2018-08-22 00:00:00"), pd.Timestamp("2018-10-17 00:00:00"), 56),
}
# Weekly (exploratory attenuation) periods: week k = Aug22 + 7*(k-1) .. +7 days.
for k in range(1, 9):
    s = pd.Timestamp("2018-08-22 00:00:00") + pd.Timedelta(days=7 * (k - 1))
    e = s + pd.Timedelta(days=7)
    PERIODS[f"week_{k}"] = (s, e, 7)


def load_raw() -> pd.DataFrame:
    """Load the raw WEM 15-minute cumulative-kWh readings."""
    df = pd.read_csv(RAW, dtype={"bedrooms": str})
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
    return df


def bedroom_block(code: str) -> int:
    """Plan Table 2 bedroom blocks.

    'EF'(efficiency)/'02'(studio)/'03'(1BR) -> 1; '04'(2BR) -> 2;
    '05'(3BR) -> 3; '06'(4BR)/'07'(5BR) -> 4.
    """
    code = str(code)
    if code in ("EF", "02", "03"):
        return 1
    if code == "04":
        return 2
    if code == "05":
        return 3
    if code in ("06", "07"):
        return 4
    raise ValueError(f"Unexpected bedrooms code: {code!r}")


def period_energy(valid: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, days: int):
    """Total energy (kWh) over [t0, t1] for one unit, using the plan endpoint rules.

    t0* = first valid reading at/after t0; t1* = last valid reading at/before t1.
    Observed total Y* = kWh(t1*) - kWh(t0*) over span T*.  When endpoint readings
    are missing the plan extrapolates the total over the full period:
    Y = Y* * (T / T*).  Average daily use = Y / days.

    Returns (avg_daily_kwh, observed_span_minutes, full_period_minutes).
    """
    after = valid[valid["reading_datetime"] >= t0]
    before = valid[valid["reading_datetime"] <= t1]
    T = (t1 - t0).total_seconds() / 60.0
    if after.empty or before.empty:
        return np.nan, np.nan, T
    t0s = after["reading_datetime"].iloc[0]
    t1s = before["reading_datetime"].iloc[-1]
    if t1s <= t0s:
        return np.nan, np.nan, T
    y_star = before["cumulative_kwh"].iloc[-1] - after["cumulative_kwh"].iloc[0]
    T_star = (t1s - t0s).total_seconds() / 60.0
    y_total = y_star * (T / T_star)  # extrapolation; factor ~=1 when endpoints present
    return y_total / days, T_star, T


def build_unit_level(df: pd.DataFrame) -> pd.DataFrame:
    # Invalid sensor readings are excluded and treated as missing (plan).
    valid = df[df["is_valid"] == 1].sort_values(["apartment_id", "reading_datetime"])

    rows = []
    for aid, g in valid.groupby("apartment_id", sort=True):
        rec = {"apartment_id": aid}
        for name, (t0, t1, days) in PERIODS.items():
            y, tstar, tfull = period_energy(g, t0, t1, days)
            rec[f"{name}_avg"] = y
            rec[f"{name}_Tstar"] = tstar
            rec[f"{name}_T"] = tfull
        rows.append(rec)
    unit = pd.DataFrame(rows)

    meta = (
        df.groupby("apartment_id")
        .agg(
            development=("development", "first"),
            bedrooms=("bedrooms", "first"),
            treatment=("treatment", "first"),
        )
        .reset_index()
    )
    unit = unit.merge(meta, on="apartment_id", how="left")
    unit["bedroom_block"] = unit["bedrooms"].map(bedroom_block)

    # Missing-baseline indicator: 1 when the observed baseline span T* is shorter
    # than the full 14-day baseline period (endpoint readings absent/invalid).
    unit["baseline_imputed_indicator"] = (
        unit["baseline_Tstar"] < unit["baseline_T"] - 1e-9
    ).astype(int)

    # Plan block FE: development x bedroom-size group x missing-baseline indicator.
    unit["block"] = (
        unit["development"].astype(int).astype(str)
        + "_"
        + unit["bedroom_block"].astype(int).astype(str)
        + "_"
        + unit["baseline_imputed_indicator"].astype(str)
    )

    # Analytic-sample rule: keep units observed >= 75% of the outcome period.
    for name in ["one_week", "eight_week"] + [f"week_{k}" for k in range(1, 9)]:
        unit[f"{name}_keep75"] = unit[f"{name}_Tstar"] >= 0.75 * unit[f"{name}_T"]
    return unit


def fit_itt(data: pd.DataFrame, outcome: str):
    """Fit the plan's primary OLS model with HC2 robust SEs.

    The missing-baseline indicator enters through the block fixed effects
    (development x bedroom group x missing-baseline), i.e. it is captured by
    alpha_b exactly as specified.  Adding it a second time as a covariate is
    not identified and has no effect on the estimated treatment contrast.
    """
    formula = f"{outcome} ~ treatment + baseline_avg + C(block)"
    return smf.ols(formula, data=data).fit(cov_type="HC2")


def result_object(model, outcome, n, estimand, decision_notes):
    b = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    dof = model.df_resid
    p = float(2 * stats.t.sf(abs(b / se), dof))
    ci = model.conf_int().loc["treatment"]
    summary = (
        "OLS avg_daily_kwh ~ treatment + baseline_avg + C(development x bedroom_block "
        "x missing_baseline); HC2 robust SE; "
        f"N={int(n)}; R2={model.rsquared:.4f}; "
        f"baseline_avg coef={model.params['baseline_avg']:.4f}"
    )
    return {
        "outcome": outcome,
        "estimate": round(b, 6),
        "standard_error": round(se, 6),
        "p_value": p,
        "n_analytic": int(n),
        "confidence_interval": [round(float(ci[0]), 6), round(float(ci[1]), 6)],
        "model_summary": summary,
        "estimand": estimand,
        "decision_notes": decision_notes,
    }


def make_notes(n):
    return (
        "Outcome = average daily energy use (kWh/day) built from 15-min cumulative WEM "
        "readings: Y* = kWh(t1*)-kWh(t0*) over the observed span, extrapolated to the "
        "full period by T/T* (plan endpoint rule). Invalid readings (is_valid==0) treated "
        "as missing; t0*=first valid reading >= period start, t1*=last valid reading <= "
        "period end. Baseline covariate = baseline average daily energy use (Aug 1-14). "
        "Block FE = development x bedroom-size group x missing-baseline indicator (plan "
        "Table 2 + plan section Statistical Models); the missing-baseline indicator is "
        "carried by the block and only 3 units are flagged, so adding it again as a "
        "covariate is not identified and leaves the treatment estimate unchanged. "
        f"Analytic sample keeps units with >=75% of the outcome period observed ({n} "
        "units qualify). ITT coefficient on `treatment`; HC2 robust SE; two-tailed test; "
        "no multiple-comparison adjustment (plan). Plan's non-personalized-letter "
        "exclusions are not applicable: the raw data contain no letter-personalization "
        "field."
    )


def main() -> None:
    df = load_raw()
    unit = build_unit_level(df)
    results = []

    primary = [
        ("one_week", "avg_daily_energy_kwh_one_week",
         "ITT effect of energy-feedback letters on average daily energy use over the "
         "one-week period (2018-08-22 to 2018-08-28)"),
        ("eight_week", "avg_daily_energy_kwh_eight_week",
         "ITT effect of energy-feedback letters on average daily energy use over the "
         "eight-week period (2018-08-22 to 2018-10-16)"),
    ]
    for name, label, estimand in primary:
        d = unit[unit[f"{name}_keep75"]].copy()
        model = fit_itt(d, f"{name}_avg")
        results.append(result_object(model, label, len(d), estimand, make_notes(len(d))))

    # Exploratory: weekly effects (attenuation over time), weeks 2-8.
    for k in range(2, 9):
        name = f"week_{k}"
        d = unit[unit[f"{name}_keep75"]].copy()
        model = fit_itt(d, f"{name}_avg")
        t0, t1, _ = PERIODS[name]
        estimand = (
            f"Exploratory ITT effect on average daily energy use in week {k} "
            f"({t0.date()} to {(t1 - pd.Timedelta(days=1)).date()})"
        )
        notes = make_notes(len(d)) + " Exploratory weekly (attenuation) analysis."
        results.append(result_object(model, f"avg_daily_energy_kwh_week_{k}", len(d),
                                     estimand, notes))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} result objects to {OUT}")
    for r in results:
        print(f"  {r['outcome']:<40} est={r['estimate']:>9.4f} se={r['standard_error']:.4f} "
              f"p={r['p_value']:.3e} n={r['n_analytic']}")
    print("\nUnits with missing-baseline indicator == 1:",
          int(unit["baseline_imputed_indicator"].sum()))
    print("Distinct blocks:", unit["block"].nunique())
    print("Treatment counts:", unit["treatment"].value_counts().to_dict())


if __name__ == "__main__":
    main()
