"""
Per-run reanalysis: GSA/OES project 1808
"Using social norms to decrease energy use in public housing" (NYCHA).

Independent analyst run. Implements the plan's primary ITT model for the
one-week and eight-week outcome periods, plus two secondary (shorter / later)
periods. Robust HC2 standard errors, block fixed effects.

Raw input: input/raw_data/nycha_energy.csv
  columns: apartment_id, development, bedrooms, treatment,
           reading_datetime, cumulative_kwh, is_valid

See work/DECISIONS.md for every methodological choice.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(HERE)
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(HERE, "results.json")

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str}, low_memory=False)
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

n_raw = len(df)
# Plan: "Excluded observations and missing data are treated the same way."
# Invalid sensor readings (is_valid == 0) are dropped before computing energy.
df_valid = df[df["is_valid"] == 1].copy()


# ---------------------------------------------------------------------------
# 2. Bedroom block per plan Table 2
#    block 1 = efficiency/studio/1BR ('EF','02','03')
#    block 2 = 2BR ('04'); block 3 = 3BR ('05'); block 4 = 4BR/5BR ('06','07')
# ---------------------------------------------------------------------------
def bedroom_block(b: str) -> int:
    if b in ("EF", "02", "03"):
        return 1
    if b == "04":
        return 2
    if b == "05":
        return 3
    if b in ("06", "07"):
        return 4
    raise ValueError(f"unexpected bedrooms value: {b!r}")


# ---------------------------------------------------------------------------
# 3. Energy over an observation period using the plan's endpoint method.
#    t0 = 00:00 first day ; t1 = 00:00 day after last day.
#    t0* = first valid reading >= t0 ; t1* = latest valid reading <= t1.
#    Y* = kwh(t1*) - kwh(t0*) ; Y = Y* * (T / T*) ; averaged over `days`.
#    Returns average daily energy use and the completeness fraction T*/T.
# ---------------------------------------------------------------------------
def period_daily_energy(valid: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, days: float):
    t_min = (t1 - t0).total_seconds() / 60.0
    rows = []
    for apt, g in valid.groupby("apartment_id", sort=True):
        g0 = g.index[g["reading_datetime"] >= t0]
        g1 = g.index[g["reading_datetime"] <= t1]
        if len(g0) == 0 or len(g1) == 0:
            rows.append((apt, np.nan, np.nan))
            continue
        row0 = valid.loc[g0[0]]
        row1 = valid.loc[g1[-1]]
        t_star = (row1["reading_datetime"] - row0["reading_datetime"]).total_seconds() / 60.0
        if t_star <= 0:
            rows.append((apt, np.nan, np.nan))
            continue
        y_star = row1["cumulative_kwh"] - row0["cumulative_kwh"]
        y_total = y_star * (t_min / t_star)
        rows.append((apt, y_total / days, t_star / t_min))
    return pd.DataFrame(rows, columns=["apartment_id", "y", "frac"]).set_index("apartment_id")


PERIODS = {
    "baseline":   (pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00"), 14.0),
    "one_week":   (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00"), 7.0),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00"), 56.0),
    "weeks_2_8":  (pd.Timestamp("2018-08-29 00:00"), pd.Timestamp("2018-10-17 00:00"), 49.0),
    "day_1":      (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-23 00:00"), 1.0),
}

# ---------------------------------------------------------------------------
# 4. Unit-level analysis frame
# ---------------------------------------------------------------------------
unit = (
    df.groupby("apartment_id")
    .agg(development=("development", "first"),
         bedrooms=("bedrooms", "first"),
         treatment=("treatment", "first"))
    .reset_index()
)
unit["bedroom_block"] = unit["bedrooms"].map(bedroom_block)

# baseline covariate (average daily energy use, Aug 1-14) + completeness fraction
base = period_daily_energy(df_valid, *PERIODS["baseline"]).rename(
    columns={"y": "baseline_energy_use", "frac": "baseline_frac"}
)
unit = unit.merge(base, on="apartment_id", how="left")

# Missing-baseline indicator: plan -> "an indicator for missing baseline energy use",
# set to 1 for units missing baseline data. Missing == invalid readings (plan treats
# them the same). Sensor gaps are scattered across every unit, so this indicator is
# constant (=1) in this dataset; see DECISIONS.md.
base_valid_frac = (
    df[(df["reading_datetime"] >= PERIODS["baseline"][0]) &
       (df["reading_datetime"] < PERIODS["baseline"][1])]
    .groupby("apartment_id")["is_valid"].mean()
)
unit["baseline_imputed_indicator"] = (
    unit["apartment_id"].map(base_valid_frac).lt(1.0).astype(int)
)

# block id = development x bedroom_size_group (randomisation strata). The plan's
# parenthetical additionally lists "missing baseline energy use"; that factor is
# constant here, so the partition is unchanged.
unit["block_id"] = unit["development"].astype(str) + "_" + unit["bedroom_block"].astype(str)

for name in ["one_week", "eight_week", "weeks_2_8", "day_1"]:
    fr = period_daily_energy(df_valid, *PERIODS[name]).rename(
        columns={"y": f"y_{name}", "frac": f"frac_{name}"}
    )
    unit = unit.merge(fr, on="apartment_id", how="left")


# ---------------------------------------------------------------------------
# 5. Fit the primary ITT model per estimand (HC2 robust SE)
#    Y = b0 + b1*T + b2*baseline_energy_use + [b3*missing] + block FE + e
# ---------------------------------------------------------------------------
def fit_estimand(name: str):
    d = unit[unit[f"frac_{name}"] >= 0.75].copy()          # 75% completeness rule
    d = d.dropna(subset=[f"y_{name}", "baseline_energy_use"]).copy()

    keep_missing = d["baseline_imputed_indicator"].nunique() > 1
    fixed = f"y_{name} ~ treatment + baseline_energy_use"
    if keep_missing:
        fixed += " + baseline_imputed_indicator"
    d["block_id"] = d["block_id"].astype("category")
    formula = fixed + " + C(block_id)"

    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    ci = model.conf_int().loc["treatment"]
    return {
        "outcome": f"average_daily_energy_kwh__{name}",
        "estimate": float(model.params["treatment"]),
        "standard_error": float(model.bse["treatment"]),
        "p_value": float(model.pvalues["treatment"]),
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": (
            f"OLS on unit-level average daily energy (kWh/day); formula: {formula}; "
            f"HC2 heteroskedasticity-robust SE; n={int(model.nobs)}; "
            f"R2={model.rsquared:.4f}"
        ),
        "estimand": ESTIMANDS[name],
        "decision_notes": (
            "Endpoint/extrapolation method to build aggregate period energy from "
            "cumulative 15-min readings (t0*=first valid reading >= period start; "
            "t1*=latest valid reading <= period end; Y = Y* x T/T*). Invalid readings "
            "(is_valid==0) treated as missing and excluded. 75%-completeness sample rule "
            "applied on T*/T. Baseline covariate (baseline_energy_use) = average daily kWh (Aug 1-14) computed "
            "with the same endpoint method. Block fixed effects = development x bedroom "
            "group (randomisation strata). baseline_imputed_indicator is constant in this "
            "dataset and therefore dropped from the fitted model. HC2 robust SE. "
            "Two-tailed tests; no multiplicity adjustment (first week nested in eight "
            "weeks; two planned tests). Reported p-values come from the t distribution; "
            "extremely small p-values underflow to 0.0 and should be read as p < 1e-300."
        ),
    }


ESTIMANDS = {
    "one_week": (
        "ITT effect of assignment to the energy-feedback letter group on average daily "
        "energy use (kWh/day) during the one week after expected receipt of the first "
        "letter (Aug 22-28, 2018), controlling for baseline energy use and block FE."
    ),
    "eight_week": (
        "ITT effect of assignment to the energy-feedback letter group on average daily "
        "energy use (kWh/day) during the eight weeks after expected receipt of the first "
        "letter (Aug 22-Oct 16, 2018), controlling for baseline energy use and block FE."
    ),
    "weeks_2_8": (
        "Secondary/persistence estimand: ITT effect on average daily energy use during "
        "weeks 2-8 (Aug 29-Oct 16, 2018), i.e. the eight-week window excluding the first "
        "week, controlling for baseline energy use and block FE."
    ),
    "day_1": (
        "Secondary/short-period estimand: ITT effect on energy use (kWh/day) on the first "
        "full day after expected receipt (Aug 22, 2018), controlling for baseline energy "
        "use and block FE."
    ),
}

results = [fit_estimand(name) for name in ["one_week", "eight_week", "weeks_2_8", "day_1"]]

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(f"raw rows={n_raw}, valid rows={len(df_valid)}")
print(f"units={len(unit)}, treated={int(unit['treatment'].sum())}")
print(f"baseline_imputed_indicator unique: {sorted(unit['baseline_imputed_indicator'].unique())}")
for r in results:
    print(f"{r['outcome']}: est={r['estimate']:.4f} se={r['standard_error']:.4f} "
          f"p={r['p_value']:.4f} n={r['n_analytic']} CI={r['confidence_interval']}")
