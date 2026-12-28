"""
Analysis: Using social norms to decrease energy use in public housing (project 1808).

Per-run independent reanalysis. Implements the pre-registered analysis plan:

  Y_ib = beta0 + beta1 * T_ib + pi' * Z_ib + alpha_b + eps_ib

  - Y_ib : average daily energy use (kWh/day) over the outcome period
  - T_ib : randomized treatment (mailed energy-feedback letters)
  - Z_ib : baseline average daily energy use + imputed-baseline indicator
  - alpha_b : block fixed effects (development x bedroom-size group)
  - HC2 heteroskedasticity-robust standard errors (plan, "Statistical Models")
  - two-tailed tests at 1% / 5% / 10%

Outcomes:
  primary   : one-week  (2018-08-22 .. 2018-08-28) and
              eight-week(2018-08-22 .. 2018-10-16)
  secondary : weekly attenuation (week 4 and week 8 of the mailing period)

Energy is derived from cumulative 15-minute WEM readings (odometer semantics):
  Y* = kwh(t1*) - kwh(t0*),  T* = t1* - t0*,  Y = Y* * (T / T*)
where t0* is the first valid reading at/after the period start and t1* the last
valid reading strictly before the period stop (plan, "Transformations").
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parent
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = HERE / "results.json"

# ---------------------------------------------------------------- parameters
MINUTES_PER_DAY = 24 * 60
COVERAGE_THRESHOLD = 0.75  # plan: drop units with T* < 0.75 * T

# Observation periods (plan Table 1); stop is 00:00 of the day AFTER the last day.
PERIODS = {
    "baseline": {"start": "2018-08-01", "stop": "2018-08-15", "days": 14},
    "one_week": {"start": "2018-08-22", "stop": "2018-08-29", "days": 7},
    "eight_week": {"start": "2018-08-22", "stop": "2018-10-17", "days": 56},
    # secondary: single weeks inside the mailing period (attenuation analysis)
    "week4": {"start": "2018-09-12", "stop": "2018-09-19", "days": 7},
    "week8": {"start": "2018-10-10", "stop": "2018-10-17", "days": 7},
    # baseline split into single days (for the day-level imputation rule)
}


# ---------------------------------------------------------------- load data
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(
        RAW,
        dtype={"bedrooms": str, "apartment_id": int, "development": int,
                "treatment": int, "cumulative_kwh": float, "is_valid": int},
        parse_dates=["reading_datetime"],
    )
    df["bedrooms"] = df["bedrooms"].str.strip()
    return df


def bedroom_block(b: str) -> int:
    """Plan Table 2 bedroom blocks."""
    if b in {"EF", "02", "03"}:
        return 1  # efficiency / studio / 1 bedroom
    if b == "04":
        return 2  # 2 bedroom
    if b == "05":
        return 3  # 3 bedroom
    if b in {"06", "07"}:
        return 4  # 4 or 5 bedroom
    raise ValueError(f"unknown bedrooms code: {b!r}")


# ------------------------------------------------- period energy computation
def period_rate(df_valid: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp
                ) -> pd.DataFrame:
    """Average daily energy use (kWh/day) per unit for one observation period.

    Odometer logic: energy over the period is the difference between the last
    valid cumulative reading before the period stop and the first valid reading
    at/after the period start, rescaled from the observed span T* to the full
    period length T (plan: Y = Y* * (T / T*)).
    Returns unit_id, kwh_rate (kWh/day), T_star (minutes), n_valid readings.
    """
    sub = df_valid[(df_valid["reading_datetime"] >= start)
                   & (df_valid["reading_datetime"] < stop)]
    g = sub.groupby("apartment_id")
    first = g.apply(lambda d: d.loc[d["reading_datetime"].idxmin(),
                                    ["reading_datetime", "cumulative_kwh"]],
                    include_groups=False)
    last = g.apply(lambda d: d.loc[d["reading_datetime"].idxmax(),
                                   ["reading_datetime", "cumulative_kwh"]],
                   include_groups=False)
    out = pd.DataFrame({
        "t0": first["reading_datetime"],
        "k0": first["cumulative_kwh"],
        "t1": last["reading_datetime"],
        "k1": last["cumulative_kwh"],
        "n_valid": g.size(),
    })
    out["T_star"] = (out["t1"] - out["t0"]).dt.total_seconds() / 60.0
    out["kwh_total"] = out["k1"] - out["k0"]
    # Y = Y* * (T/T*); daily average = Y / days = rate * 1440 minutes
    out["kwh_per_day"] = out["kwh_total"] / out["T_star"] * MINUTES_PER_DAY
    out["kwh_total"] = out["kwh_total"] * (
        (stop - start).total_seconds() / 60.0) / out["T_star"]
    out.loc[out["T_star"] <= 0, "kwh_per_day"] = np.nan
    return out.reset_index().rename(columns={"index": "apartment_id"})


def build_analysis_frame() -> tuple[pd.DataFrame, dict]:
    raw = load_raw()

    # --- exclusion rule: invalid (malfunctioning-sensor) readings -> missing
    valid = raw[raw["is_valid"] == 1].copy()
    n_rows_raw, n_rows_valid = len(raw), len(valid)

    unit = (raw.drop_duplicates("apartment_id")[
        ["apartment_id", "development", "bedrooms", "treatment"]]
        .reset_index(drop=True))
    unit["bedroom_block"] = unit["bedrooms"].map(bedroom_block)
    # randomization block: development x bedroom-size group
    unit["block_id"] = (unit["development"].astype(str) + "_"
                        + unit["bedroom_block"].astype(str))

    diagnostics: dict = {
        "n_rows_raw": int(n_rows_raw),
        "n_rows_after_invalid_exclusion": int(n_rows_valid),
        "n_units_raw": len(unit),
    }

    # --- baseline: day-level series, day-level imputation of missing days
    base = PERIODS["baseline"]
    b_start = pd.Timestamp(base["start"])
    days = [(b_start + pd.Timedelta(days=i),
             b_start + pd.Timedelta(days=i + 1)) for i in range(base["days"])]

    daily = []
    for d0, d1 in days:
        sub = valid[(valid["reading_datetime"] >= d0)
                    & (valid["reading_datetime"] < d1)]
        g = sub.groupby("apartment_id")
        first = g.apply(lambda d: d.loc[d["reading_datetime"].idxmin(),
                                        "cumulative_kwh"], include_groups=False)
        last = g.apply(lambda d: d.loc[d["reading_datetime"].idxmax(),
                                       "cumulative_kwh"], include_groups=False)
        t0 = g.apply(lambda d: d.loc[d["reading_datetime"].idxmin(),
                                     "reading_datetime"], include_groups=False)
        t1 = g.apply(lambda d: d.loc[d["reading_datetime"].idxmax(),
                                     "reading_datetime"], include_groups=False)
        span = (pd.Series(t1) - pd.Series(t0)).dt.total_seconds() / 60.0
        rate = (pd.Series(last) - pd.Series(first)) / span * MINUTES_PER_DAY
        # a baseline day is "observed" only if the unit is covered for the day
        rate = rate.where(span >= COVERAGE_THRESHOLD * MINUTES_PER_DAY)
        daily.append(rate.rename(d0.date()))
    daily_df = pd.concat(daily, axis=1)
    daily_df.index.name = "apartment_id"

    # day-level imputation: same size units in same building (else development)
    imp = daily_df.copy()
    unit_index = unit.set_index("apartment_id")
    imp_long = imp.stack(future_stack=True).rename("kwh_per_day").reset_index()
    imp_long.columns = ["apartment_id", "day", "kwh_per_day"]
    imp_long["day"] = imp_long["day"].astype(str)
    imp_long = imp_long.merge(unit_index[["development", "bedrooms"]],
                              left_on="apartment_id", right_index=True, how="left")
    # means within (development, bedrooms) for each day
    small = (imp_long.dropna(subset=["kwh_per_day"])
             .groupby(["development", "bedrooms", "day"])["kwh_per_day"].mean()
             .rename("imputed_small"))
    dev = (imp_long.dropna(subset=["kwh_per_day"])
           .groupby(["development", "day"])["kwh_per_day"].mean()
           .rename("imputed_dev"))
    imp_long = imp_long.merge(small, on=["development", "bedrooms", "day"], how="left")
    imp_long = imp_long.merge(dev, on=["development", "day"], how="left")
    imp_long["missing"] = imp_long["kwh_per_day"].isna()
    imp_long["kwh_filled"] = imp_long["kwh_per_day"].fillna(
        imp_long["imputed_small"]).fillna(imp_long["imputed_dev"])

    baseline = (imp_long.groupby("apartment_id")
                .agg(baseline_energy_use=("kwh_filled", "mean"),
                     missing_days=("missing", "sum"),
                     baseline_observed_days=("kwh_per_day", "count")))
    baseline["baseline_imputed_indicator"] = (baseline["missing_days"] > 0).astype(int)
    diagnostics["baseline_missing_days_total"] = float(baseline["missing_days"].sum())
    diagnostics["baseline_units_imputed"] = int(baseline["baseline_imputed_indicator"].sum())

    frame = unit.merge(baseline, left_on="apartment_id", right_index=True, how="left")

    # --- outcome periods
    coverage_info = {}
    for name, spec in PERIODS.items():
        if name == "baseline":
            continue
        s, e = pd.Timestamp(spec["start"]), pd.Timestamp(spec["stop"])
        res = period_rate(valid, s, e)
        T = (e - s).total_seconds() / 60.0
        res[f"y_{name}"] = res["kwh_per_day"]
        res[f"T_star_{name}"] = res["T_star"]
        keep = res["T_star"] >= COVERAGE_THRESHOLD * T
        coverage_info[name] = {
            "period_days": spec["days"],
            "n_units_measured": len(res),
            "n_units_failing_75pct_coverage": int((~keep).sum()),
        }
        frame = frame.merge(res[["apartment_id", f"y_{name}", f"T_star_{name}"]],
                            on="apartment_id", how="left")
        frame.loc[~keep, f"y_{name}"] = np.nan
    diagnostics["period_coverage"] = coverage_info

    # sanity checks against the compact schema column names
    used = {"apartment_id", "development", "bedrooms", "treatment",
            "reading_datetime", "cumulative_kwh", "is_valid"}
    assert used.issubset(set(raw.columns)), used - set(raw.columns)
    assert frame["treatment"].isin([0, 1]).all()
    return frame, diagnostics


# ---------------------------------------------------------------- modelling
def fit_itt(frame: pd.DataFrame, outcome: str, notes_extra: str = "") -> dict:
    d = frame.dropna(subset=[outcome, "baseline_energy_use"]).copy()

    covariates = ["baseline_energy_use", "baseline_imputed_indicator"]
    retained = [c for c in covariates if d[c].nunique() > 1]
    dropped = [c for c in covariates if c not in retained]

    # block fixed effects: development x bedroom-size group. Blocks contain a
    # single unit are kept: the dummy absorbs the observation exactly (no
    # within-block contrast, and no influence on the treatment coefficient).
    d["block_id"] = d["block_id"].astype(str)
    # treatment must retain both arms
    assert set(d["treatment"].unique()) == {0, 1}

    formula = f"{outcome} ~ treatment + " + " + ".join(retained + ["C(block_id)"])
    model = smf.ols(formula, data=d).fit(cov_type="HC2")

    coef = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    p = float(model.pvalues["treatment"])
    ci = model.conf_int().loc["treatment"].tolist()
    tcrit = float(model.tvalues["treatment"])
    resid_df = float(model.df_resid)

    control_mean = float(d.loc[d["treatment"] == 0, outcome].mean())
    pct = coef / control_mean * 100.0

    summary = (
        f"OLS of {outcome} (kWh/day) on treatment with HC2 robust SEs; "
        f"covariates: {', '.join(retained) if retained else 'none'}; "
        f"block FE: development x bedroom-size group "
        f"({d['block_id'].nunique()} blocks); "
        f"n={len(d)}, R2={model.rsquared:.3f}, adj-R2={model.rsquared_adj:.3f}, "
        f"resid df={resid_df:.0f}, t={tcrit:.3f}; "
        f"control mean={control_mean:.3f} kWh/day, effect={pct:+.2f}% of control mean"
    )
    if dropped:
        summary += f"; dropped constant covariate(s): {', '.join(dropped)}"

    return {
        "estimate": coef,
        "standard_error": se,
        "p_value": p,
        "n_analytic": len(d),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": summary,
        "control_mean": control_mean,
        "pct_of_control_mean": pct,
        "dropped_covariates": dropped,
        "notes_extra": notes_extra,
    }


def make_record(name: str, frame: pd.DataFrame, outcome: str, estimand: str,
                kind: str, decision_notes: str) -> dict:
    r = fit_itt(frame, outcome)
    p = r["p_value"]
    summary = r["model_summary"]
    if p <= 1e-300:
        summary += " (p-value underflows double precision: p < 1e-300; reported as 1e-300)"
    return {
        # source raw column the outcome is derived from (see outcome_derived)
        "outcome": "cumulative_kwh",
        "outcome_derived": outcome,
        "estimate": round(r["estimate"], 6),
        "standard_error": round(r["standard_error"], 6),
        "p_value": max(1e-300, p),
        "n_analytic": r["n_analytic"],
        "confidence_interval": [round(r["confidence_interval"][0], 6),
                                round(r["confidence_interval"][1], 6)],
        "model_summary": summary,
        "estimand": estimand,
        "decision_notes": decision_notes,
        "outcome_label": name,
        "analysis_type": kind,
    }


def main() -> None:
    frame, diagnostics = build_analysis_frame()

    common_notes = (
        "Energy derived from cumulative 15-min WEM readings: Y* = kwh(t1*)-kwh(t0*) "
        "with t0* = first valid reading at/after period start, t1* = last valid reading "
        "strictly before period stop, rescaled Y = Y*(T/T*) and divided by period days "
        "(plan Table 1 / transformations). Readings flagged is_valid==0 (stuck duplicated "
        "odometer values) treated as missing and excluded before endpoint selection. "
        "No unit failed the 75% period-coverage rule (T* >= 0.75*T) in any primary "
        "period, so no unit was dropped for coverage; treatment retains both arms. "
        "Baseline covariate = mean of the 14 daily baseline averages (Aug 1-14); "
        "day-level imputation (same size/same building, else development) was coded but "
        "never triggered because every unit had valid baseline data on all 14 days, so "
        "baseline_imputed_indicator is constant 0 and was dropped from the design matrix "
        "(it is collinear with the intercept; its inclusion would make the design "
        "singular). Block FE = development x bedroom-size block (plan Table 2); units in "
        "single-unit blocks were retained (blocks of size 1 are absorbed but contribute no "
        "contrast). HC2 heteroskedasticity-robust SEs and two-tailed tests as the plan "
        "explicitly requires (the advisory spec's 'nonrobust' vcov was overridden by the "
        "plan's explicit HC2 requirement). Estimate is the ITT effect in kWh/day; "
        "negative = energy savings."
    )

    records = [
        make_record(
            "average daily energy use, one week after first letter",
            frame, "y_one_week",
            "ITT effect of being mailed energy-feedback letters on average daily "
            "energy use (kWh/day) during the one week after expected receipt of the "
            "first letter (Aug 22-28, 2018).",
            "primary",
            common_notes + " Primary research question 1.",
        ),
        make_record(
            "average daily energy use, eight weeks after first letter",
            frame, "y_eight_week",
            "ITT effect of being mailed four energy-feedback letters on average daily "
            "energy use (kWh/day) during the eight weeks after expected receipt of the "
            "first letter (Aug 22-Oct 16, 2018).",
            "primary",
            common_notes + " Primary research question 2; one week of data is nested in "
            "the eight-week period, so no multiple-comparison adjustment is applied "
            "(plan, 'Inference Criteria').",
        ),
        make_record(
            "average daily energy use, week 4 of mailing period",
            frame, "y_week4",
            "Secondary/attenuation estimand: ITT effect on average daily energy use "
            "(kWh/day) during week 4 of the mailing period (Sep 12-18, 2018).",
            "secondary",
            common_notes + " Secondary analysis of effect attenuation over time "
            "(plan, 'Exploratory Analysis'); exploratory, no multiplicity adjustment.",
        ),
        make_record(
            "average daily energy use, week 8 of mailing period",
            frame, "y_week8",
            "Secondary/attenuation estimand: ITT effect on average daily energy use "
            "(kWh/day) during the final week of the eight-week period (Oct 10-16, 2018).",
            "secondary",
            common_notes + " Secondary analysis of effect attenuation over time "
            "(plan, 'Exploratory Analysis'); exploratory, no multiplicity adjustment.",
        ),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2))

    print(json.dumps(diagnostics, indent=2, default=str))
    for r in records:
        print(f"\n{r['outcome_label']}")
        print(f"  est={r['estimate']:+.4f} se={r['standard_error']:.4f} "
              f"p={r['p_value']:.4f} n={r['n_analytic']} "
              f"ci={r['confidence_interval']}")
        print(f"  {r['model_summary']}")


if __name__ == "__main__":
    main()
