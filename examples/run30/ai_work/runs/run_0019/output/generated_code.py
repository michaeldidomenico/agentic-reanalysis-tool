"""
Agentic reanalysis -- Project 1808: "Using social norms to decrease energy
use in public housing" (NYCHA).

Independent analyst run. This script operationalises the analysis plan
(plan_text.md) for the two pre-specified primary intent-to-treat (ITT)
estimands plus one clearly-labelled exploratory attenuation estimand.

Data: input/raw_data/nycha_energy.csv
  apartment_id, development, bedrooms, treatment, reading_datetime,
  cumulative_kwh, is_valid

Output: output/results.json  (JSON array of result objects)
"""

import json
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(HERE, "input", "raw_data", "nycha_energy.csv")
OUTDIR = os.path.join(HERE, "output")
os.makedirs(OUTDIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Load raw 15-minute interval data
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW, dtype={"bedrooms": str})
df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Exclude malfunctioning-sensor records: keep only valid readings (plan:
# "exclude energy use records ... due to malfunctioning sensors"). Invalid rows
# are stuck-meter repeats (cumulative value unchanged); dropping them leaves the
# monotone cumulative odometer at the genuine valid readings.
valid = df[df["is_valid"] == 1].copy()


# ---------------------------------------------------------------------------
# 2. Period energy extraction with the plan's missing-endpoint rule
#    t0* = first valid reading at/after the period start
#    t1* = last  valid reading at/before the period stop
#    Y*  = read(t1*) - read(t0*),  T* = t1* - t0*   ; total Y = Y* * (T / T*)
#    Average daily energy use = Y / T = Y* / T*.
# ---------------------------------------------------------------------------
def period_stats(t0, t1, period_days):
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    first = (
        valid[valid["reading_datetime"] >= t0]
        .groupby("apartment_id")
        .first()
    )
    last = (
        valid[valid["reading_datetime"] <= t1]
        .groupby("apartment_id")
        .last()
    )
    out = pd.DataFrame(index=sorted(df["apartment_id"].unique()))
    out["t0"] = first["reading_datetime"]
    out["t1"] = last["reading_datetime"]
    out["kwh0"] = first["cumulative_kwh"]
    out["kwh1"] = last["cumulative_kwh"]
    out["Tstar_days"] = (out["t1"] - out["t0"]).dt.total_seconds() / 86400.0
    out["Ystar"] = out["kwh1"] - out["kwh0"]
    # 75% completeness rule: T* >= 0.75 * T
    out["complete"] = out["Tstar_days"] >= 0.75 * period_days
    out["total_kwh"] = out["Ystar"] * (period_days / out["Tstar_days"])
    out["avg_daily"] = out["total_kwh"] / period_days  # == Ystar / Tstar
    return out


# Baseline: Aug 1 - Aug 14, 2018 (stop = 00:00 Aug 15) -> 14 days
base = period_stats("2018-08-01 00:00", "2018-08-15 00:00", 14.0)
# Primary RQ1: one week Aug 22 - Aug 28 (stop = 00:00 Aug 29) -> 7 days
one = period_stats("2018-08-22 00:00", "2018-08-29 00:00", 7.0)
# Primary RQ2: eight weeks Aug 22 - Oct 16 (stop = 00:00 Oct 17) -> 56 days
eight = period_stats("2018-08-22 00:00", "2018-10-17 00:00", 56.0)
# Exploratory attenuation: weeks 2-8, Aug 29 - Oct 16 -> 49 days
w28 = period_stats("2018-08-29 00:00", "2018-10-17 00:00", 49.0)


# ---------------------------------------------------------------------------
# 3. Unit-level analysis frame
# ---------------------------------------------------------------------------
meta = (
    df.groupby("apartment_id")
    .agg(
        development=("development", "first"),
        bedrooms=("bedrooms", "first"),
        treatment=("treatment", "first"),
    )
)
meta["baseline_energy_use"] = base["avg_daily"]
meta["one_week_energy"] = one["avg_daily"]
meta["eight_week_energy"] = eight["avg_daily"]
meta["weeks_2_8_energy"] = w28["avg_daily"]

# Bedroom blocks (plan Table 2)
bed_block = {"EF": "1", "02": "1", "03": "1", "04": "2", "05": "3", "06": "4", "07": "4"}
meta["bedroom_block"] = meta["bedrooms"].map(bed_block)
meta["block"] = meta["development"].astype(str) + "_" + meta["bedroom_block"]

# Missing-baseline handling. A baseline day is "missing" only if no valid
# readings exist for it; the plan imputes such days using same-size units in the
# same building. Here every unit-day has valid readings, so no unit requires
# imputation. We still construct the indicator explicitly.
meta["baseline_imputed_indicator"] = 0
base_missing = base.loc[meta.index, "avg_daily"].isna() | ~base.loc[meta.index, "complete"]
meta.loc[base_missing, "baseline_imputed_indicator"] = 1
if base_missing.any():
    # same building x bedroom mean fallback
    grp = meta.groupby(["development", "bedrooms"])["baseline_energy_use"]
    meta["baseline_energy_use"] = meta["baseline_energy_use"].fillna(
        meta.groupby(["development", "bedrooms"])["baseline_energy_use"].transform("mean")
    )
    meta["baseline_energy_use"] = meta["baseline_energy_use"].fillna(meta["baseline_energy_use"].mean())


# ---------------------------------------------------------------------------
# 4. Model fitting
# ---------------------------------------------------------------------------
def fit_itt(data, outcome, period_days, label, notes):
    d = data.dropna(subset=[outcome, "baseline_energy_use"]).copy()
    # 75% completeness rule applied on the specific outcome period
    keep = d["complete"] if "complete" in d else pd.Series(True, index=d.index)
    d = d[keep]
    assert d["treatment"].nunique() == 2, "treatment must have both levels"

    # Covariates: baseline energy use + missing-baseline indicator (drop if constant)
    cov = "baseline_energy_use"
    if d["baseline_imputed_indicator"].nunique() > 1:
        cov += " + baseline_imputed_indicator"
    # Block FE: development x bedroom block (x missing baseline, all-zero here)
    formula = f"{outcome} ~ treatment + {cov} + C(block)"

    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    est = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    p = float(model.pvalues["treatment"])
    ci = [float(model.conf_int().loc["treatment", 0]),
          float(model.conf_int().loc["treatment", 1])]

    return {
        "outcome": outcome,
        "estimate": est,
        "standard_error": se,
        "p_value": p,
        "n_analytic": int(model.nobs),
        "confidence_interval": ci,
        "model_summary": (
            f"OLS: {formula}; vcov=HC2; n={int(model.nobs)}; "
            f"R2={model.rsquared:.4f}; treatment = ITT of feedback letters; "
            f"outcome = average daily energy use (kWh/day) over {period_days} days."
        ),
        "estimand": label,
        "decision_notes": notes,
    }


results = []

meta["complete"] = one["complete"].reindex(meta.index).values
results.append(fit_itt(
    meta, "one_week_energy", 7.0,
    "ITT effect of feedback letters on average daily energy use during the one-week "
    "outcome period (Aug 22-28, 2018) [PRIMARY RQ1]",
    "Primary RQ1. Outcome = average daily kWh over Aug 22-28 (7 days). Baseline energy "
    "use (Aug 1-14 avg daily kWh) and missing-baseline indicator as covariates; block "
    "fixed effects = development x bedroom-block. HC2 heteroskedasticity-robust SEs per "
    "plan. Invalid (stuck-meter) readings dropped; missing endpoints handled by the "
    "plan's t0*/t1* nearest-valid rule with T/T* rescaling. No unit failed the 75% "
    "completeness rule, so n=196. Treatment is a single random-assignment indicator; "
    "no non-personalized-letter indicator exists in the data, so all units retained.",
))

meta["complete"] = eight["complete"].reindex(meta.index).values
results.append(fit_itt(
    meta, "eight_week_energy", 56.0,
    "ITT effect of feedback letters on average daily energy use during the eight-week "
    "outcome period (Aug 22 - Oct 16, 2018) [PRIMARY RQ2]",
    "Primary RQ2. Outcome = average daily kWh over Aug 22 - Oct 16 (56 days). Same model, "
    "covariates and HC2 SEs as RQ1; baseline covariate Aug 1-14. Eight-week period covers "
    "all four mailings. Analytic sample identical to RQ1 (all units pass 75% rule). No "
    "multiple-comparison adjustment (plan: last week embedded in 8-week window; two "
    "planned tests).",
))

# Exploratory attenuation estimand (plan: examine attenuation over time)
d28 = w28.reindex(meta.index)
meta_w28 = meta.assign(complete=d28["complete"], weeks_2_8_energy=d28["avg_daily"])
results.append(fit_itt(
    meta_w28, "weeks_2_8_energy", 49.0,
    "EXPLORATORY: ITT effect on average daily energy use during weeks 2-8 "
    "(Aug 29 - Oct 16, 2018), examined for attenuation over time",
    "Exploratory only (not one of the two planned primary tests). Weeks 2-8 (Aug 29 - "
    "Oct 16, 49 days) excludes the first-week window of RQ1 to gauge attenuation of the "
    "letter effect after the first feedback week. Same model specification and HC2 SEs.",
))

with open(os.path.join(OUTDIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
