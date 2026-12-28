"""
Agentic reanalysis -- OES project 1808 "Using social norms to decrease energy use
in public housing".

Implements the analysis plan's primary statistical model for the two research
questions:
    RQ1 (one week)  : ITT effect of the first feedback letter on average daily
                      energy use, Aug 22 - Aug 28, 2018.
    RQ2 (eight week): ITT effect of four feedback letters on average daily
                      energy use, Aug 22 - Oct 16, 2018.

Model (per plan):
    Y_ib = b0 + b1 * T_ib + pi' * Z_ib + alpha_b + e_ib
where
    Y_ib   = average daily energy use during the outcome period,
    T_ib   = treatment indicator (`treatment`),
    Z_ib   = (`baseline_energy_use`, `baseline_imputed_indicator`),
    alpha_b= block fixed effects = development x bedroom_block x missing-baseline,
and HC2 heteroskedasticity-robust standard errors.

Energy use is derived from the cumulative 15-minute WEM readings exactly as the
plan specifies: Y = cum(t1) - cum(t0), with endpoint substitution/extrapolation
for units whose endpoint readings are missing.
"""

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

RUN_DIR = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/run30/ai_work/runs/run_0022"
RAW = os.path.join(RUN_DIR, "input", "raw_data", "nycha_energy.csv")
OUT = os.path.join(RUN_DIR, "output", "results.json")

# --------------------------------------------------------------------------
# 1. Load raw data.  `bedrooms` is stored as a zero-padded string ('EF','02',...)
# --------------------------------------------------------------------------
df = pd.read_csv(RAW, parse_dates=["reading_datetime"], dtype={"bedrooms": str}, low_memory=False)
df = df.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Exclude records flagged as malfunctioning sensors (treated as missing; plan).
assert {"apartment_id", "development", "bedrooms", "treatment",
        "reading_datetime", "cumulative_kwh", "is_valid"}.issubset(df.columns)
valid = df[df["is_valid"] == 1].copy()

# --------------------------------------------------------------------------
# 2. Observation-period definitions (plan Table 1).
#    t0 = 00:00 first day, t1 = 00:00 day after last day (half-open interval).
# --------------------------------------------------------------------------
PERIODS = {
    "one_week":   ("2018-08-22 00:00", "2018-08-29 00:00", 7),
    "eight_week": ("2018-08-22 00:00", "2018-10-17 00:00", 56),
}
BASELINE = ("2018-08-01 00:00", "2018-08-15 00:00", 14)


def period_energy(frame, t0, t1, days):
    """Average daily energy use over [t0, t1) using the cumulative endpoint rule.

    t0* = first valid reading at/after t0, t1* = last valid reading before t1.
    Y*   = cum(t1*) - cum(t0*), T* = t1* - t0*.
    Reported average daily use = Y* / T*_in_days, which is algebraically the
    plan's Y* x (T / T*) divided by the number of days in the period.
    Returns (avg_daily, span_minutes, endpoint_extrapolated).
    """
    t0 = pd.Timestamp(t0)
    t1 = pd.Timestamp(t1)
    g = frame[(frame["reading_datetime"] >= t0) & (frame["reading_datetime"] < t1)]
    if len(g) < 2:
        return np.nan, np.nan, np.nan
    ts0 = g["reading_datetime"].iloc[0]
    ts1 = g["reading_datetime"].iloc[-1]
    ystar = float(g["cumulative_kwh"].iloc[-1] - g["cumulative_kwh"].iloc[0])
    span_days = (ts1 - ts0).total_seconds() / 86400.0
    if span_days <= 0:
        return np.nan, np.nan, np.nan
    avg = ystar / span_days
    span_min = (ts1 - ts0).total_seconds() / 60.0
    # endpoint extrapolation needed if the exact grid endpoints were unavailable
    extrap = int(ts0 > t0 or ts1 < (t1 - pd.Timedelta(minutes=15)))
    return avg, span_min, extrap


records = []
hours_valid = valid.groupby("apartment_id")["is_valid"].size()  # helper
for apt, g in valid.groupby("apartment_id", sort=True):
    rec = {"apartment_id": apt}
    rec["baseline_energy_use"], rec["_base_span"], _ = period_energy(g, *BASELINE)
    for name, (t0, t1, days) in PERIODS.items():
        rec[f"{name}_avg_daily"], rec[f"_{name}_span"], rec[f"_{name}_extrap"] = \
            period_energy(g, t0, t1, days)
    records.append(rec)

unit = pd.DataFrame(records)

# --------------------------------------------------------------------------
# 3. Unit-level metadata and bedroom blocks (plan Table 2).
# --------------------------------------------------------------------------
meta = (df.groupby("apartment_id")
          .agg(development=("development", "first"),
               bedrooms=("bedrooms", "first"),
               treatment=("treatment", "first"))
          .reset_index())
unit = unit.merge(meta, on="apartment_id")

BEDROOM_BLOCK = {"EF": 1, "02": 1, "03": 1, "04": 2, "05": 3, "06": 4, "07": 4}
unit["bedroom_block"] = unit["bedrooms"].map(BEDROOM_BLOCK)

# --------------------------------------------------------------------------
# 4. Missing-baseline indicator.  The plan creates a unit-level indicator for
#    imputed baseline energy.  In this dataset every unit has a few invalid
#    (malfunctioning-sensor) baseline readings, i.e. the indicator is 1 for all
#    units and has no cross-sectional variation.
# --------------------------------------------------------------------------
base_mask = (df["reading_datetime"] >= pd.Timestamp(BASELINE[0])) & \
            (df["reading_datetime"] < pd.Timestamp(BASELINE[1]))
base_invalid = df[base_mask].groupby("apartment_id")["is_valid"].apply(lambda s: int((s == 0).any()))
unit["baseline_imputed_indicator"] = unit["apartment_id"].map(base_invalid).fillna(1).astype(int)

# Block fixed effects: development x bedroom_block x missing-baseline indicator.
unit["block"] = (unit["development"].astype(str) + "_" +
                 unit["bedroom_block"].astype(str) + "_" +
                 unit["baseline_imputed_indicator"].astype(str))

# --------------------------------------------------------------------------
# 5. Exclusions.
#    (a) outcome-specific 75% coverage rule: T* >= 0.75 * T (in minutes).
#    (b) units whose baseline/outcome could not be computed.
#    (c) singleton block cells (leverage == 1 breaks HC2); none should remain
#        after construction but guard anyway.
#    (d) plan's non-personalised-letter exclusion is not applicable: the data
#        contain no indicator of personalised vs non-personalised letters.
# --------------------------------------------------------------------------
def prepare(name):
    d = unit.copy()
    t = dict(one_week=7, eight_week=56)[name]
    span_col = f"_{name}_span"
    d = d[d[span_col] >= 0.75 * t * 1440]
    d = d.dropna(subset=[f"{name}_avg_daily", "baseline_energy_use",
                         "treatment", "block"])
    sz = d.groupby("block")["apartment_id"].transform("size")
    d = d[sz > 1].copy()
    return d

# --------------------------------------------------------------------------
# 6. Fit the primary model for each research question.
# --------------------------------------------------------------------------
results = []

SPEC = {
    "one_week": dict(
        outcome="average_daily_energy_use_one_week",
        label="average daily energy use (kWh/day), Aug 22 - Aug 28, 2018",
        estimand="ITT effect of the first energy-feedback letter on average daily "
                 "energy use during the one week after expected receipt",
    ),
    "eight_week": dict(
        outcome="average_daily_energy_use_eight_week",
        label="average daily energy use (kWh/day), Aug 22 - Oct 16, 2018",
        estimand="ITT effect of four energy-feedback letters on average daily "
                 "energy use during the eight weeks after expected receipt",
    ),
}

for name, spec in SPEC.items():
    d = prepare(name)
    outcome = f"{name}_avg_daily"

    # baseline_imputed_indicator is constant in this dataset -> collinear with the
    # intercept.  Drop it from the estimation formula (documented decision).
    indicator_constant = d["baseline_imputed_indicator"].nunique() == 1
    covars = "baseline_energy_use"
    if not indicator_constant:
        covars += " + baseline_imputed_indicator"

    formula = f"{outcome} ~ treatment + {covars} + C(block)"
    model = smf.ols(formula, data=d).fit(cov_type="HC2")

    ci = model.conf_int().loc["treatment"].values
    est = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    pval = float(model.pvalues["treatment"])
    control_mean = float(d.loc[d["treatment"] == 0, outcome].mean())

    results.append({
        "outcome": spec["outcome"],
        "estimate": est,
        "standard_error": se,
        "p_value": pval,
        "n_analytic": int(model.nobs),
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "model_summary": (
            f"OLS: {spec['outcome']} ~ treatment + baseline_energy_use + C(block); "
            f"block = development x bedroom_block x baseline_imputed_indicator; "
            f"HC2 heteroskedasticity-robust SEs; n={int(model.nobs)}, R2={model.rsquared:.4f}"
        ),
        "estimand": spec["estimand"],
        "decision_notes": (
            f"Outcome = {spec['label']}, derived from cumulative 15-minute WEM "
            f"readings via Y=cum(t1*)-cum(t0*) with the plan's endpoint "
            f"substitution/extrapolation (avg daily = Y*/span_days). Invalid "
            f"readings (is_valid==0) excluded. Excluded units with <75% outcome "
            f"coverage (T*<0.75T) and singleton block cells. "
            f"baseline_imputed_indicator is 1 for every unit (all units have "
            f"malfunctioning-sensor baseline readings) so it is collinear with the "
            f"intercept and dropped from the estimation formula; the block fixed "
            f"effects therefore reduce to development x bedroom_block. "
            f"Non-personalised-letter exclusion not applicable (no such field). "
            f"Effect = {est:.3f} kWh/day vs control mean {control_mean:.3f} "
            f"({100*est/control_mean:.1f}%). "
            f"CI = [{ci[0]:.3f}, {ci[1]:.3f}], p = {pval:.3g}."
        ),
    })

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
