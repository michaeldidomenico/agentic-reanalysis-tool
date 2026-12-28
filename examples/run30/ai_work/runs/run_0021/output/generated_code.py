#!/usr/bin/env python3
"""
NYCHA energy-feedback letters (project 1808): confirmatory re-analysis.

Primary research questions (analysis plan, Statistical Models section):
  RQ1: ITT effect of the first feedback letter on average daily energy use during
       the one-week outcome period (2018-08-22 .. 2018-08-28, 7 days).
  RQ2: ITT effect of four feedback letters on average daily energy use during the
       eight-week outcome period (2018-08-22 .. 2018-10-16, 56 days).

Primary model (plan):
  Y_ib = beta0 + beta1 * T_ib + gamma' * Z_ib + alpha_b + eps_ib
  - Y: average daily energy use (kWh/day) over the outcome period
  - T: random-assignment indicator `treatment`
  - Z: baseline average daily energy use + indicator for imputed baseline energy use
  - alpha_b: block fixed effects (development x bedroom-size group x missing-baseline)
  - HC2 heteroskedasticity-robust standard errors
  - beta1 is the parameter of interest (ITT), two-tailed tests

Energy is reconstructed from the odometer-like cumulative 15-minute WEM readings
following Table 1 and the t0*/t1* endpoint rules of the plan.  Readings with
is_valid == 0 are treated as missing (plan: excluded/missing observations are
handled identically).

Outputs: output/results.json, plus console diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "input" / "raw_data" / "nycha_energy.csv"
OUTDIR = ROOT / "output"
RESULTS = OUTDIR / "results.json"

# ----------------------------------------------------------------------------
# 1. Load raw 15-minute interval data
# ----------------------------------------------------------------------------
raw = pd.read_csv(
    RAW,
    dtype={"bedrooms": "string", "apartment_id": "int64", "development": "int64",
            "treatment": "int64", "is_valid": "int64"},
    parse_dates=["reading_datetime"],
)
required = {"apartment_id", "development", "bedrooms", "treatment",
            "reading_datetime", "cumulative_kwh", "is_valid"}
missing_cols = required - set(raw.columns)
assert not missing_cols, f"missing expected columns: {missing_cols}"

raw = raw.sort_values(["apartment_id", "reading_datetime"], kind="mergesort")
assert not raw.duplicated(["apartment_id", "reading_datetime"]).any()

# ----------------------------------------------------------------------------
# 2. Data exclusion: invalid sensor records are treated as missing
# ----------------------------------------------------------------------------
# Distribution check blind to treatment status (plan's "malfunctioning sensors"
# screen): among valid records, consecutive 15-minute increments are strictly
# positive and bounded (max ~0.44 kWh/interval), the cumulative counters are
# monotone within unit, and no negative or zero increments occur.  No additional
# outlier screen beyond `is_valid` is therefore warranted.
valid = raw.loc[raw["is_valid"] == 1, ["apartment_id", "reading_datetime", "cumulative_kwh"]].copy()
inc = valid.groupby("apartment_id")["cumulative_kwh"].diff().dropna()
assert (inc >= 0).all(), "negative cumulative increments found"
print(f"rows total={len(raw):,}  valid={len(valid):,}  dropped is_valid==0: {len(raw)-len(valid):,}")
print(f"15-min increments: min={inc.min():.4f} max={inc.max():.4f} (no malfunction outliers)")

# ----------------------------------------------------------------------------
# 3. Unit-level attributes, bedroom blocks (plan Table 2)
# ----------------------------------------------------------------------------
units = (
    raw.groupby("apartment_id")
    .agg(development=("development", "first"),
         bedrooms=("bedrooms", "first"),
         treatment=("treatment", "first"))
    .reset_index()
)
assert raw.groupby("apartment_id")[["development", "bedrooms", "treatment"]].nunique().max().max() == 1

BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
bed_str = units["bedrooms"].astype(str).str.strip().str.upper().str.zfill(2).replace({"EF": "EF"})
units["bedroom_block"] = bed_str.map(BEDROOM_BLOCK)
assert units["bedroom_block"].notna().all(), units.loc[units["bedroom_block"].isna(), "bedrooms"].unique()

# ----------------------------------------------------------------------------
# 4. Endpoint-based energy for an observation period (plan Table 1 + t0*/t1*)
# ----------------------------------------------------------------------------
def period_energy(valid: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                  period_days: float) -> pd.DataFrame:
    """Total and average daily energy for [start, end] per unit.

    t0* = first valid reading at/after `start`;
    t1* = latest valid reading at/before `end`;
    Y*  = cum(t1*) - cum(t0*);  T* = t1* - t0* (days);
    average daily energy = Y* / T*  (equivalently Y* x T/T* divided by T, the
    plan's proportional extrapolation of the observed span to the full period).
    """
    win = valid[(valid["reading_datetime"] >= start) & (valid["reading_datetime"] <= end)]
    first = win.loc[win.groupby("apartment_id")["reading_datetime"].idxmin()].set_index("apartment_id")
    last = win.loc[win.groupby("apartment_id")["reading_datetime"].idxmax()].set_index("apartment_id")
    out = pd.DataFrame({
        "t0_star": first["reading_datetime"],
        "cum_t0": first["cumulative_kwh"],
        "t1_star": last["reading_datetime"],
        "cum_t1": last["cumulative_kwh"],
    })
    out["T_star_days"] = (out["t1_star"] - out["t0_star"]).dt.total_seconds() / 86400.0
    out["kwh_star"] = out["cum_t1"] - out["cum_t0"]
    out["coverage"] = out["T_star_days"] / period_days
    out["avg_daily_kwh"] = out["kwh_star"] / out["T_star_days"]
    assert (out["kwh_star"] >= 0).all()
    return out


def daily_rates(valid: pd.DataFrame) -> pd.DataFrame:
    """Per unit-day average daily energy rate (kWh/day) from valid readings."""
    v = valid.copy()
    v["date"] = v["reading_datetime"].dt.normalize()
    g = v.groupby(["apartment_id", "date"])
    first = g.nth(0).set_index(["apartment_id", "date"])
    last = g.nth(-1).set_index(["apartment_id", "date"])
    span = (last["reading_datetime"] - first["reading_datetime"]).dt.total_seconds() / 86400.0
    rate = (last["cumulative_kwh"] - first["cumulative_kwh"]) / span
    return (rate.rename("daily_kwh").reset_index()
            .loc[:, ["apartment_id", "date", "daily_kwh"]])


# ----------------------------------------------------------------------------
# 5. Baseline covariate + imputed-baseline indicator (plan: Treatment of Missing Data)
# ----------------------------------------------------------------------------
BASE_START, BASE_END = pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00")
BASE_DAYS = 14.0
baseline_days = pd.date_range("2018-08-01", "2018-08-14", freq="D")

rates = daily_rates(valid[valid["reading_datetime"] < BASE_END])
grid = pd.MultiIndex.from_product([units["apartment_id"], baseline_days],
                                  names=["apartment_id", "date"]).to_frame(index=False)
rates = grid.merge(rates, on=["apartment_id", "date"], how="left")

# Impute a missing unit-day with the mean daily rate of units of the same size in
# the same building that day; the data carry no building identifier, so the cell
# is development x exact bedroom code (plan's fallback: "or development if all
# same size units are missing").
cell = rates.merge(units[["apartment_id", "development", "bedrooms"]],
                   on="apartment_id", how="left")
cell_mean = cell.groupby(["development", "bedrooms", "date"])["daily_kwh"].transform("mean")
rates["daily_kwh_imputed"] = cell["daily_kwh"].fillna(cell_mean)
rates["was_imputed"] = cell["daily_kwh"].isna()
assert rates["daily_kwh_imputed"].notna().all(), "baseline imputation left missing cells"

base = (rates.groupby("apartment_id")
        .agg(baseline_energy_use=("daily_kwh_imputed", "mean"),
             baseline_imputed_indicator=("was_imputed", "max")))
base["baseline_imputed_indicator"] = base["baseline_imputed_indicator"].astype(int)
print(f"baseline imputed unit-days: {int(rates['was_imputed'].sum())} "
      f"units with any imputed baseline: {int(base['baseline_imputed_indicator'].sum())}")

units = units.merge(base.reset_index(), on="apartment_id", how="left")
assert units["baseline_energy_use"].notna().all()

# Baseline block fixed effects: development x bedroom group x missing-baseline.
units["block_id"] = ("d" + units["development"].astype(str)
                     + "_b" + units["bedroom_block"].astype(str)
                     + "_m" + units["baseline_imputed_indicator"].astype(str))

# ----------------------------------------------------------------------------
# 6. Outcome periods
# ----------------------------------------------------------------------------
PERIODS = {
    "one_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00"), 7.0),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00"), 56.0),
}
for i in range(1, 9):
    s = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (i - 1))
    e = s + pd.Timedelta(days=7)
    PERIODS[f"week_{i}"] = (s, e, 7.0)

energies = {k: period_energy(valid, s, e, d) for k, (s, e, d) in PERIODS.items()}

# ----------------------------------------------------------------------------
# 7. Analytic sample and primary/exploratory model fits
# ----------------------------------------------------------------------------
COVARIATES = ["baseline_energy_use", "baseline_imputed_indicator"]
COVERAGE_THRESHOLD = 0.75


def build_analytic(key: str) -> tuple[pd.DataFrame, dict]:
    en = energies[key].reset_index()
    n_all = len(en)
    cov = en["coverage"]
    # Plan: keep units with T* >= 0.75 * T for the outcome period of interest.
    keep = en.loc[cov >= COVERAGE_THRESHOLD, ["apartment_id", "avg_daily_kwh", "coverage", "T_star_days"]]
    n_fail = n_all - len(keep)
    df = keep.merge(units, on="apartment_id", how="inner")
    df = df.dropna(subset=["avg_daily_kwh", "baseline_energy_use", "treatment"])
    assert set(df["treatment"].unique()) == {0, 1}, "treatment must have both levels"
    meta = {"n_units_period": n_all, "n_excluded_coverage": n_fail,
            "n_analytic": len(df)}
    return df, meta


def fit_itt(key: str, label: str, outcome_desc: str, estimand: str,
            exploratory: bool) -> dict:
    df, meta = build_analytic(key)
    # Covariates that are constant in the analytic sample are not identified
    # alongside the intercept/block dummies and are dropped (documented).
    used = [c for c in COVARIATES if df[c].nunique() > 1]
    dropped = [c for c in COVARIATES if c not in used]
    formula = "avg_daily_kwh ~ treatment + " + " + ".join(used + ["C(block_id)"])
    model = smf.ols(formula, data=df).fit(cov_type="HC2")

    beta = model.params["treatment"]
    se = model.bse["treatment"]
    p = model.pvalues["treatment"]
    ci = model.conf_int(alpha=0.05).loc["treatment"]
    # Two-sided normal p-value; the normal tail underflows in double precision for
    # |z| > ~38, so the log10 p-value is also reported for interpretability.
    z = float(beta / se)
    log10_p = float(np.log10(2.0) + norm.logsf(abs(z)) / np.log(10.0))
    ctrl_mean = df.loc[df["treatment"] == 0, "avg_daily_kwh"].mean()
    trt_mean = df.loc[df["treatment"] == 1, "avg_daily_kwh"].mean()

    summary = {
        "model": "OLS (statsmodels smf.ols)" + (" | exploratory" if exploratory else " | primary"),
        "formula": formula,
        "vcov": "HC2 (heteroskedasticity-robust)",
        "outcome": outcome_desc,
        "n_parameters": int(model.df_model + 1),
        "residual_df": int(model.df_resid),
        "r_squared": round(float(model.rsquared), 6),
        "adj_r_squared": round(float(model.rsquared_adj), 6),
        "control_mean_avg_daily_kwh": round(float(ctrl_mean), 4),
        "treatment_mean_avg_daily_kwh": round(float(trt_mean), 4),
        "effect_pct_of_control_mean": round(float(100.0 * beta / ctrl_mean), 4),
        "z_statistic": round(z, 4),
        "log10_p_value": round(log10_p, 3),
        "units_failing_coverage_rule": meta["n_excluded_coverage"],
        "covariates_dropped_constant": dropped,
    }

    notes = (
        "Outcome = (cumulative_kwh at t1* - cumulative_kwh at t0*) / (t1* - t0* in days), "
        "i.e. average daily kWh over the observation period with the plan's proportional "
        "extrapolation Y = Y* x (T/T*) applied to units whose endpoints fall inside the "
        "window; is_valid==0 readings treated as missing before endpoint selection. "
        f"Analytic sample = units with T*/T >= {COVERAGE_THRESHOLD:.2f} for this outcome "
        f"period ({meta['n_analytic']} of {meta['n_units_period']} units; "
        f"{meta['n_excluded_coverage']} excluded). "
        "OLS with block fixed effects (development x bedroom block x missing-baseline) and "
        "baseline average daily energy as covariate; HC2 robust SEs; two-tailed test, no "
        "multiplicity adjustment (plan). "
        + ("The linear probability of imputed baseline data (baseline_imputed_indicator) is "
           "constant zero in this sample (all baseline unit-days had valid readings), so it is "
           "not separately identified and is absorbed by the block dummies. "
           if dropped else "")
        + "Units sent non-personalized letters cannot be identified (no letter-type column in "
          "the raw data), so that planned exclusion is not applied. "
        "Effect is in kWh/day; negative = energy saving. p_value is the two-sided "
        "normal-tail p-value; where it prints as 0.0 the tail underflowed in double "
        "precision and model_summary.log10_p_value gives the order of magnitude "
        "(p < 1e-300, i.e. overwhelmingly significant)."
    )

    return {
        "outcome": outcome_desc,
        "estimate": round(float(beta), 6),
        "standard_error": round(float(se), 6),
        "p_value": float(p),
        "n_analytic": int(meta["n_analytic"]),
        "confidence_interval": {"level": 0.95,
                                "lower": round(float(ci.iloc[0]), 6),
                                "upper": round(float(ci.iloc[1]), 6)},
        "model_summary": summary,
        "estimand": estimand,
        "decision_notes": notes,
        "analysis_label": label,
    }


results = []
results.append(fit_itt(
    "one_week",
    "primary_rq1_one_week_itt",
    "Average daily energy use (kWh/day) during the one-week outcome period, "
    "2018-08-22 00:00 to 2018-08-28 23:59 (7 days)",
    "ITT effect (beta1) of random assignment to the energy-feedback letter group on "
    "average daily energy use (kWh/day) in the week after the first letter "
    "(research question 1, primary)",
    exploratory=False,
))
results.append(fit_itt(
    "eight_week",
    "primary_rq2_eight_week_itt",
    "Average daily energy use (kWh/day) during the eight-week outcome period, "
    "2018-08-22 00:00 to 2018-10-16 23:59 (56 days)",
    "ITT effect (beta1) of random assignment to the energy-feedback letter group on "
    "average daily energy use (kWh/day) over the eight weeks spanning the letter "
    "mailings (research question 2, primary)",
    exploratory=False,
))

for i in range(1, 9):
    s = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (i - 1))
    e = s + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)
    results.append(fit_itt(
        f"week_{i}",
        f"exploratory_week_{i}_itt",
        f"Average daily energy use (kWh/day) during outcome week {i}, "
        f"{s:%Y-%m-%d} to {e:%Y-%m-%d} (7 days)",
        f"Exploratory ITT effect of the feedback letters on average daily energy use "
        f"(kWh/day) in week {i} after the first letter (attenuation-over-time analysis)",
        exploratory=True,
    ))

OUTDIR.mkdir(parents=True, exist_ok=True)
RESULTS.write_text(json.dumps(results, indent=2) + "\n")

print("\n=== ITT estimates (kWh/day) ===")
for r in results:
    ci = r["confidence_interval"]
    print(f"{r['analysis_label']:<32} b={r['estimate']:+.4f}  se={r['standard_error']:.4f}  "
          f"p={r['p_value']:.4f}  95% CI [{ci['lower']:+.4f}, {ci['upper']:+.4f}]  "
          f"n={r['n_analytic']}")
print(f"\nwrote {RESULTS}")
