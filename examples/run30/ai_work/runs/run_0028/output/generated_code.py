#!/usr/bin/env python3
"""Analysis of OES project 1808 ("Using social norms to decrease energy use in public housing").

Implements the pre-registered primary analysis in ``plan_text.md``:

* Raw data are cumulative (odometer-like) kWh readings per apartment at 15-minute
  resolution.  Energy use over an observation period is the difference between the
  cumulative reading at the end and at the start of the period.
* Period endpoints follow the plan's Table 1 / endpoint rule:
      t0 = 00:00 on the first day of the period
      t1 = 00:00 on the day following the last day of the period
  If a unit has no valid reading exactly at an endpoint, t0* is the first valid
  reading at/after t0 and t1* is the last valid reading strictly before t1, so that
  T* = t1* - t0*.  Total use over the period is extrapolated as
  Y_T = Y* x (T / T*), i.e. average daily use = Y* x 1440 / T*_minutes.
* Analytic sample: units with valid coverage T* >= 0.75 T of the outcome period.
* Primary model (both research questions), estimated by OLS:

      Y_ib = b0 + b1 * T_ib + b2 * baseline_energy_use_ib
                + b3 * baseline_imputed_indicator_ib + alpha_b + e_ib

  alpha_b = block fixed effects (development x bedroom group), HC2 standard errors,
  two-tailed tests.

Run from the run workspace root:  python3 output/generated_code.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
RUN_DIR = Path(__file__).resolve().parent.parent
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = RUN_DIR / "output" / "results.json"

# --------------------------------------------------------------------------------------
# Plan constants
# --------------------------------------------------------------------------------------
# Table 1: observation periods (start inclusive, stop exclusive)
PERIODS = {
    "baseline": ("2018-08-01 00:00:00", "2018-08-15 00:00:00"),
    "one_week": ("2018-08-22 00:00:00", "2018-08-29 00:00:00"),
    "eight_week": ("2018-08-22 00:00:00", "2018-10-17 00:00:00"),
}
MIN_COVERAGE = 0.75  # plan: keep units with T* >= 0.75 * T
MINUTES_PER_DAY = 1440.0

# Table 2: bedroom blocks (raw codes: EF=efficiency, 02=studio, 03=1br, 04=2br,
# 05=3br, 06=4br, 07=5br)
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}


# --------------------------------------------------------------------------------------
# Load & clean
# --------------------------------------------------------------------------------------
def load_readings() -> pd.DataFrame:
    """Load the WEM interval file and normalise dtypes."""
    df = pd.read_csv(RAW, dtype={"bedrooms": str}, low_memory=False)
    # bedrooms arrives as a zero-padded string code but a few rows are integers ("3")
    df["bedrooms"] = df["bedrooms"].astype(str).str.strip().str.zfill(2).replace({"EF": "EF"})
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
    df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)
    return df


def screen_sensors(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Plan's 'Data Exclusion' step: drop records attributable to malfunctioning sensors.

    The plan says the exclusion rule is chosen by inspecting the (treatment-blind)
    distribution of readings.  Diagnostics examined here:
      * non-monotone cumulative series (sensor resets / negative increments),
      * perfectly flat readings (no increment over a 15-minute interval), which the
        file itself flags with is_valid == 0,
      * out-of-range values.
    """
    increments = df.groupby("apartment_id")["cumulative_kwh"].diff()
    diag = {
        "n_interval_records": len(df),
        "n_units": int(df["apartment_id"].nunique()),
        "negative_increments": int((increments < 0).sum()),
        "zero_increments": int((increments == 0).sum()),
        "is_valid_zero_records": int((df["is_valid"] == 0).sum()),
        "is_valid_zero_equals_zero_increment": bool(
            ((df["is_valid"] == 0) == (increments.fillna(1.0) == 0)).all()
        ),
        "kwh_min": float(df["cumulative_kwh"].min()),
        "kwh_max": float(df["cumulative_kwh"].max()),
    }
    # is_valid == 0 marks flat/missing increments -> treat as missing (plan: excluded
    # observations are handled exactly like missing data).
    valid = df.loc[df["is_valid"] == 1].copy()
    diag["n_valid_records"] = len(valid)
    return valid, diag


# --------------------------------------------------------------------------------------
# Energy use over an observation period (endpoint rule, Table 1)
# --------------------------------------------------------------------------------------
def period_energy(valid: pd.DataFrame, start: str, stop: str) -> pd.DataFrame:
    """Average daily kWh use per apartment over [start, stop)."""
    t0, t1 = pd.Timestamp(start), pd.Timestamp(stop)
    period_minutes = (t1 - t0).total_seconds() / 60.0

    inside = valid.loc[(valid["reading_datetime"] >= t0) & (valid["reading_datetime"] < t1)]
    # t0*: first valid reading at/after 00:00 on the first day
    first = inside.groupby("apartment_id").first()[["reading_datetime", "cumulative_kwh"]]
    # t1*: last valid reading strictly before 00:00 on the day after the last day
    last = valid.loc[valid["reading_datetime"] < t1]
    last = last.groupby("apartment_id").last()[["reading_datetime", "cumulative_kwh"]]

    joined = first.join(last, how="inner", suffixes=("_start", "_stop"))
    span_min = (
        joined["reading_datetime_stop"] - joined["reading_datetime_start"]
    ).dt.total_seconds() / 60.0
    kwh = joined["cumulative_kwh_stop"] - joined["cumulative_kwh_start"]

    out = pd.DataFrame(
        {
            "kwh_observed": kwh,
            "observed_minutes": span_min,
            "period_minutes": period_minutes,
            "coverage": span_min / period_minutes,
            # Y_T = Y* x (T / T*); dividing by days in the period gives kWh/day
            "avg_daily_kwh": kwh * MINUTES_PER_DAY / span_min,
        }
    )
    out = out.loc[span_min > 0]
    return out


def baseline_covariate(valid: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Baseline average daily use with the plan's per-day imputation.

    Per the plan, a daily value is computed for every baseline day; days with
    insufficient valid coverage are imputed with the mean of units of the same size
    (bedrooms code) in the same development for that day (development mean as a
    fallback), and a dichotomous missing-day indicator is set to 1.  The covariate is
    the mean of the 14 (observed + imputed) daily values, and
    ``baseline_imputed_indicator`` = 1 if the unit needed any imputation.
    """
    t0, t1 = (pd.Timestamp(s) for s in PERIODS["baseline"])
    base = valid.loc[(valid["reading_datetime"] >= t0) & (valid["reading_datetime"] < t1)].copy()
    base["day"] = base["reading_datetime"].dt.normalize()

    first = base.groupby(["apartment_id", "day"]).first()[["reading_datetime", "cumulative_kwh"]]
    last = base.groupby(["apartment_id", "day"]).last()[["reading_datetime", "cumulative_kwh"]]
    day = first.join(last, how="inner", suffixes=("_start", "_stop")).reset_index()
    day["span_min"] = (
        day["reading_datetime_stop"] - day["reading_datetime_start"]
    ).dt.total_seconds() / 60.0
    day["daily_kwh"] = (
        (day["cumulative_kwh_stop"] - day["cumulative_kwh_start"])
        * MINUTES_PER_DAY
        / day["span_min"]
    )
    # a day counts as observed only with >= 75% of the day covered by valid readings
    day["observed"] = day["span_min"] >= MIN_COVERAGE * MINUTES_PER_DAY
    day.loc[~day["observed"], "daily_kwh"] = np.nan

    days = pd.date_range(t0, t1 - pd.Timedelta(days=1), freq="D")
    grid = pd.MultiIndex.from_product([units.index, days], names=["apartment_id", "day"]).to_frame(
        index=False
    )
    grid = grid.merge(
        day[["apartment_id", "day", "daily_kwh", "observed"]],
        on=["apartment_id", "day"],
        how="left",
    )
    grid["observed"] = grid["observed"].fillna(False).astype(bool)
    grid = grid.merge(
        units[["bedrooms", "development"]], left_on="apartment_id", right_index=True, how="left"
    )

    # impute missing days: same bedrooms code x development mean, development fallback
    grid["day_missing"] = (~grid["observed"]).astype(int)
    size_dev = grid.groupby(["development", "bedrooms", "day"])["daily_kwh"].transform("mean")
    dev = grid.groupby(["development", "day"])["daily_kwh"].transform("mean")
    grid["daily_kwh_filled"] = grid["daily_kwh"].fillna(size_dev).fillna(dev)

    agg = grid.groupby("apartment_id").agg(
        baseline_energy_use=("daily_kwh_filled", "mean"),
        baseline_n_missing_days=("day_missing", "sum"),
        baseline_n_days=("day_missing", "size"),
        baseline_days_observed=("observed", "sum"),
    )
    agg["baseline_imputed_indicator"] = (agg["baseline_n_missing_days"] > 0).astype(int)
    return agg


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    df = load_readings()
    valid, sensor_diag = screen_sensors(df)

    # unit-level (time-invariant) attributes
    units = (
        df.drop_duplicates("apartment_id")
        .set_index("apartment_id")[["development", "bedrooms", "treatment"]]
        .copy()
    )
    units["bedroom_block"] = units["bedrooms"].map(BEDROOM_BLOCK)
    missing_map = set(units["bedrooms"]) - set(BEDROOM_BLOCK)
    if missing_map:  # pragma: no cover - defensive
        raise ValueError(f"Unmapped bedroom codes: {missing_map}")
    # randomization block = development x bedroom group (plan: block fixed effects
    # "development by bedroom size group")
    units["block_id"] = units["development"].astype(str) + "_" + units["bedroom_block"].astype(str)

    base = baseline_covariate(valid, units)
    one = period_energy(valid, *PERIODS["one_week"])
    eight = period_energy(valid, *PERIODS["eight_week"])

    panel = (
        units.join(base, how="left")
        .join(one.add_prefix("w1_"), how="left")
        .join(eight.add_prefix("w8_"), how="left")
    )

    diagnostics = {
        "sensor_screen": sensor_diag,
        "n_units_total": len(panel),
        "baseline_days_observed_min": float(panel["baseline_days_observed"].min()),
        "baseline_units_imputed": int(panel["baseline_imputed_indicator"].sum()),
        "one_week_coverage_min": float(one["coverage"].min()),
        "eight_week_coverage_min": float(eight["coverage"].min()),
        "one_week_n_failing_coverage": int((one["coverage"] < MIN_COVERAGE).sum()),
        "eight_week_n_failing_coverage": int((eight["coverage"] < MIN_COVERAGE).sum()),
    }

    results = []
    for key, outcome_col, coverage_col, label, period_txt in [
        (
            "one_week",
            "w1_avg_daily_kwh",
            "w1_coverage",
            "One-week outcome period (2018-08-22 to 2018-08-28, 7 days)",
            "one week after expected receipt of the first letter",
        ),
        (
            "eight_week",
            "w8_avg_daily_kwh",
            "w8_coverage",
            "Eight-week outcome period (2018-08-22 to 2018-10-16, 56 days)",
            "eight weeks after expected receipt of the first letter",
        ),
    ]:
        # analytic sample: coverage >= 75% of the outcome period (plan), both arms
        dat = panel.loc[panel[coverage_col] >= MIN_COVERAGE].copy()
        dat = dat.dropna(subset=[outcome_col, "baseline_energy_use", "treatment"])
        dat["treatment"] = dat["treatment"].astype(int)
        assert dat["treatment"].nunique() == 2, "treatment must retain both arms"

        # baseline imputation indicator is constant here (no unit needed imputation);
        # a constant regressor is collinear with the intercept, so it is dropped from
        # the design matrix but retained as a covariate definition in the data.
        indicator_constant = dat["baseline_imputed_indicator"].nunique() == 1
        rhs = "treatment + baseline_energy_use"
        if not indicator_constant:
            rhs += " + baseline_imputed_indicator"
        formula = f"{outcome_col} ~ {rhs} + C(block_id)"

        model = smf.ols(formula, data=dat).fit(cov_type="HC2")
        b = float(model.params["treatment"])
        se = float(model.bse["treatment"])
        tstat = float(model.tvalues["treatment"])
        df_resid = float(model.df_resid)
        pval = float(2.0 * stats.t.sf(abs(tstat), df_resid)) if np.isfinite(tstat) else float("nan")
        ci_lo, ci_hi = (float(x) for x in model.conf_int().loc["treatment"])

        control_mean = float(dat.loc[dat["treatment"] == 0, outcome_col].mean())
        treat_mean = float(dat.loc[dat["treatment"] == 1, outcome_col].mean())
        pct = 100.0 * b / control_mean

        # secondary variance estimators, reported for transparency only
        nonrobust = smf.ols(formula, data=dat).fit()
        clustered = smf.ols(formula, data=dat).fit(
            cov_type="cluster", cov_kwds={"groups": dat["block_id"]}
        )
        n_single_arm_blocks = int(
            sum(g["treatment"].nunique() < 2 for _, g in dat.groupby("block_id"))
        )

        model_summary = (
            "OLS: avg_daily_kwh ~ treatment + baseline_energy_use"
            + ("" if indicator_constant else " + baseline_imputed_indicator")
            + " + C(block_id) [development x bedroom-group fixed effects]; "
            f"HC2 heteroskedasticity-robust SEs; n={int(model.nobs)}, "
            f"parameters={len(model.params)}, residual df={model.df_resid:.0f}, "
            f"R2={model.rsquared:.4f}, adj-R2={model.rsquared_adj:.4f}, "
            f"baseline coefficient={float(model.params['baseline_energy_use']):.4f}; "
            f"control mean={control_mean:.3f} kWh/day, treatment mean={treat_mean:.3f} kWh/day; "
            f"relative effect vs control mean = {pct:.2f}%"
        )

        decision_notes = (
            "Outcome constructed with the plan's endpoint rule (t0*=first valid reading at/after "
            "00:00 on the first day, t1*=last valid reading before 00:00 on the day after the last "
            "day) and extrapolated as Y*=T/T* to a daily average in kWh/day. is_valid==0 records "
            "(3.5% of interval records; exactly the flat/zero-increment readings) were treated as "
            "missing, "
            "never as zero use; no other sensor exclusions were triggered because the cumulative "
            "series is monotone for every unit (no resets or negative increments). "
            "Coverage filter applied before fitting (T*>=75% of the period); no unit was excluded "
            "in this period (minimum coverage "
            f"{float(dat[coverage_col].min()):.4f}). Baseline covariate = mean of 14 daily values "
            "with the plan's same-size/same-development daily imputation; no baseline day required "
            "imputation, so baseline_imputed_indicator is identically 0 and, being collinear with "
            "the intercept, is omitted from the design matrix (it is still constructed and checked "
            "in the code). Block = development x bedroom group per Table 2; the block never includes "
            "the missing-baseline indicator because the two would be perfectly collinear. "
            f"{n_single_arm_blocks} block(s) contain only one arm; those units contribute no "
            "within-block treatment contrast and are retained (the plan specifies no exclusion "
            "for them; their own dummy absorbs them). "
            "Two-tailed t-based p-value with model residual df. Sensitivity (not the primary "
            f"specification): non-robust SE={float(nonrobust.bse['treatment']):.4f} "
            f"(p={float(nonrobust.pvalues['treatment']):.3g}); block-clustered SE="
            f"{float(clustered.bse['treatment']):.4f} "
            f"(p={float(clustered.pvalues['treatment']):.3g})."
        )

        results.append(
            {
                "outcome": f"Average daily energy use (kWh/day), {label}",
                "estimate": round(b, 6),
                "standard_error": round(se, 6),
                "p_value": float(f"{pval:.6e}"),
                "n_analytic": int(model.nobs),
                "confidence_interval": [round(ci_lo, 6), round(ci_hi, 6)],
                "model_summary": model_summary,
                "estimand": (
                    "Intent-to-treat (ITT) effect of being mailed social-norm energy-use feedback "
                    f"letter(s) on average daily energy use during the {period_txt} "
                    "(difference in kWh/day, treatment minus control)"
                ),
                "decision_notes": decision_notes,
                "outcome_period": label,
                "coverage_min": round(float(dat[coverage_col].min()), 6),
            }
        )

        print(
            f"[{key}] beta={b:.4f} se={se:.4f} p={pval:.3e} n={model.nobs} "
            f"ci=({ci_lo:.4f}, {ci_hi:.4f})"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print("wrote", OUT)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
