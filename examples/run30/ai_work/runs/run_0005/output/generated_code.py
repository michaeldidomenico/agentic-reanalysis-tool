"""Reanalysis of the NYCHA energy-feedback study (project 1808).

Independent per-run analysis. Implements the pre-registered analysis plan:

  * Unit-level outcome = average daily energy use (kWh/day) over the
    one-week (Aug 22-28, 2018) and eight-week (Aug 22 - Oct 16, 2018) periods.
  * Energy use over a period is the difference between cumulative WEM
    (`cumulative_kwh`) readings at the period endpoints, using the first/last
    *valid* (`is_valid == 1`) readings when an exact endpoint reading is
    unavailable, rescaled by T / T* (observed span / full span).
  * Baseline covariate = average daily energy use over Aug 1 - Aug 15, 2018.
  * Primary model:
        outcome ~ treatment + baseline_energy_use
                  + baseline_imputed_indicator + C(block)
    with `block` = development x bedroom-size-group, fitted by OLS with
    heteroskedasticity-robust HC2 standard errors.
  * Units are excluded when the observed span covers < 75 % of the outcome
    period (T* / T < 0.75).

Every referenced column name is a real column of the raw CSV (verified below):
apartment_id, development, bedrooms, treatment, reading_datetime,
cumulative_kwh, is_valid.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "input" / "raw_data" / "nycha_energy.csv"
RESULTS_JSON = ROOT / "output" / "results.json"

REQUIRED_COLUMNS = [
    "apartment_id",
    "development",
    "bedrooms",
    "treatment",
    "reading_datetime",
    "cumulative_kwh",
    "is_valid",
]

# Table 2 of the analysis plan: bedroom blocks.
BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}

# Observation periods (Table 1).  end is exclusive (00:00 of the day after).
BASELINE = ("2018-08-01 00:00:00", "2018-08-15 00:00:00", 14)
PERIODS = {
    "one_week": ("2018-08-22 00:00:00", "2018-08-29 00:00:00", 7),
    "eight_week": ("2018-08-22 00:00:00", "2018-10-17 00:00:00", 56),
}
# Secondary "by week" series (weeks 2..8; week 1 == primary one-week outcome).
for _w in range(2, 9):
    _s = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (_w - 1))
    _e = _s + pd.Timedelta(days=7)
    PERIODS[f"week_{_w}"] = (_s.isoformat(sep=" "), _e.isoformat(sep=" "), 7)

MIN_COVERAGE = 0.75  # plan: include units with T* >= 0.75 * T


# --------------------------------------------------------------------------- #
# Load and verify
# --------------------------------------------------------------------------- #
def load_data() -> pd.DataFrame:
    df = pd.read_csv(
        RAW_CSV,
        dtype={"bedrooms": str},  # keep leading zeros ("02" .. "07")
        parse_dates=["reading_datetime"],
    )
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing expected columns: {missing}")
    return df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Energy-use derivation
# --------------------------------------------------------------------------- #
def period_energy(series, unit, start, end):
    """Energy (kWh) and coverage (T*/T) for `unit` over [start, end).

    Uses the first valid reading at/after `start` and the last valid reading
    at/before `end`; rescales to the full period (plan's endpoint method).
    """
    times, kwh = series[unit]
    i0 = np.searchsorted(times, np.datetime64(start), side="left")
    i1 = np.searchsorted(times, np.datetime64(end), side="right") - 1
    if i0 >= len(times) or i1 < 0 or i1 < i0:
        return np.nan, np.nan
    t0, k0 = times[i0], kwh[i0]
    t1, k1 = times[i1], kwh[i1]
    total_s = (end - start).total_seconds()
    span_s = (t1 - t0) / np.timedelta64(1, "s")
    if span_s <= 0:
        return np.nan, np.nan
    energy = (k1 - k0) * total_s / span_s
    return float(energy), float(span_s / total_s)


def build_unit_dataset(df: pd.DataFrame) -> pd.DataFrame:
    attrs = df.groupby("apartment_id").agg(
        development=("development", "first"),
        bedrooms=("bedrooms", "first"),
        treatment=("treatment", "first"),
    )
    attrs["bedroom_block"] = attrs["bedrooms"].map(BEDROOM_BLOCK)
    attrs["block"] = (
        attrs["development"].astype(str) + "_" + attrs["bedroom_block"].astype(str)
    )

    # Valid (non-malfunctioning) readings only; invalid readings are treated
    # as missing per the plan's sensor-exclusion rule.
    valid = df[df["is_valid"] == 1]
    series = {
        u: (g["reading_datetime"].to_numpy(), g["cumulative_kwh"].to_numpy())
        for u, g in valid.groupby("apartment_id")
    }

    records = []
    base_start = pd.Timestamp(BASELINE[0])
    base_end = pd.Timestamp(BASELINE[1])
    base_days = BASELINE[2]
    for unit in attrs.index:
        rec = {"apartment_id": unit}
        energy, cov = period_energy(series, unit, base_start, base_end)
        rec["baseline_energy_use"] = energy / base_days if not np.isnan(energy) else np.nan
        rec["baseline_coverage"] = cov
        for name, (s, e, days) in PERIODS.items():
            energy, cov = period_energy(series, unit, pd.Timestamp(s), pd.Timestamp(e))
            rec[f"{name}_daily"] = energy / days if not np.isnan(energy) else np.nan
            rec[f"{name}_coverage"] = cov
        records.append(rec)

    dataset = pd.DataFrame(records).set_index("apartment_id").join(attrs)

    # Baseline day-completeness check -> imputation indicator.  Baseline days
    # are unit-days Aug 1..Aug 14; none are missing in this dataset, so no
    # imputation is triggered and the indicator is identically zero.
    ind = _baseline_missing_indicator(df)
    dataset["baseline_imputed_indicator"] = dataset.index.map(ind).fillna(0).astype(int)
    return dataset


def _baseline_missing_indicator(df: pd.DataFrame) -> pd.Series:
    valid = df[(df["is_valid"] == 1)].copy()
    valid["date"] = valid["reading_datetime"].dt.normalize()
    days = pd.date_range("2018-08-01", "2018-08-14", freq="D")
    have = valid[valid["date"].isin(days)].groupby(["apartment_id", "date"]).size()
    units = df["apartment_id"].unique()
    full = pd.MultiIndex.from_product([units, days], names=["apartment_id", "date"])
    present = have.reindex(full).notna()
    # 1 if the unit is missing any valid reading on any baseline day.
    any_missing = (~present).groupby(level="apartment_id").any()
    return any_missing.astype(int)


# --------------------------------------------------------------------------- #
# Model fitting
# --------------------------------------------------------------------------- #
def fit_itt(dataset: pd.DataFrame, name: str) -> dict:
    outcome = f"{name}_daily"
    coverage = f"{name}_coverage"

    mask = dataset[outcome].notna() & (dataset[coverage] >= MIN_COVERAGE)
    sample = dataset.loc[mask].copy()

    # Model covariates from the plan.  The missing-baseline indicator is kept
    # only when it varies (here it is a structural zero -> absorbed by intercept).
    terms = ["treatment", "baseline_energy_use"]
    if sample["baseline_imputed_indicator"].nunique() > 1:
        terms.append("baseline_imputed_indicator")
    formula = f"{outcome} ~ " + " + ".join(terms) + " + C(block)"

    model = smf.ols(formula, data=sample).fit(cov_type="HC2")
    ci_lo, ci_hi = model.conf_int(alpha=0.05).loc["treatment"]
    control_mean = sample.loc[sample["treatment"] == 0, outcome].mean()
    coef = float(model.params["treatment"])
    pct = 100.0 * coef / control_mean

    summary = (
        f"OLS (HC2 robust SE); formula: {formula}; N={int(model.nobs)}; "
        f"R2={model.rsquared:.4f}; control mean={control_mean:.3f} kWh/day; "
        f"ITT effect={coef:.3f} kWh/day ({pct:.2f}% of control mean)."
    )
    notes = (
        "Excluded unit-periods with endpoint coverage T*/T < 0.75 (none were "
        "excluded here). Invalid sensor readings (is_valid==0) treated as missing. "
        "Block FE = development x bedroom-size-group; the missing-baseline "
        "indicator was identically zero (no missing baseline day) and is absorbed "
        "by the intercept. See work/DECISIONS.md."
    )
    return {
        "outcome": f"average daily energy use (kWh/day) over {name} period",
        "estimate": coef,
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(model.pvalues["treatment"]),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci_lo), float(ci_hi)],
        "model_summary": summary,
        "estimand": None,  # filled by caller
        "decision_notes": notes,
    }


def main() -> None:
    df = load_data()
    dataset = build_unit_dataset(df)

    results = []

    r = fit_itt(dataset, "one_week")
    r["estimand"] = "primary_ITT_one_week_average_daily_energy_use"
    r["outcome"] = (
        "average daily energy use (kWh/day), one week after first letter "
        "(Aug 22-28, 2018)"
    )
    results.append(r)

    r = fit_itt(dataset, "eight_week")
    r["estimand"] = "primary_ITT_eight_week_average_daily_energy_use"
    r["outcome"] = (
        "average daily energy use (kWh/day), eight weeks after first letter "
        "(Aug 22 - Oct 16, 2018)"
    )
    results.append(r)

    for w in range(2, 9):
        r = fit_itt(dataset, f"week_{w}")
        r["estimand"] = f"secondary_ITT_week_{w}_average_daily_energy_use"
        r["outcome"] = f"average daily energy use (kWh/day), study week {w}"
        results.append(r)

    # Secondary: past the eight-week period.  Raw data end 2018-10-16 23:45,
    # so no post-period observations exist -> not estimable.
    results.append(
        {
            "outcome": "average daily energy use (kWh/day) past the eight-week period",
            "estimate": None,
            "standard_error": None,
            "p_value": None,
            "n_analytic": 0,
            "confidence_interval": None,
            "model_summary": "Not estimable: raw data end 2018-10-16 23:45, "
            "with no observations after the eight-week outcome window.",
            "estimand": "secondary_ITT_post_eight_week_average_daily_energy_use",
            "decision_notes": "No data available after Oct 16, 2018; the "
            "pre-registered secondary outcome cannot be estimated in this extract.",
        }
    )

    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} result objects to {RESULTS_JSON}")


if __name__ == "__main__":
    main()
