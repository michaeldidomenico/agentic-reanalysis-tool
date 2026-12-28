"""
Reanalysis of OES study 1808 "Using social norms to decrease energy use in public
housing" (NYCHA).  Independent analyst run -- decisions documented in
work/DECISIONS.md.

Primary estimands (pre-specified):
  RQ1: ITT effect of the first energy-feedback letter on AVERAGE DAILY energy use
       during the one-week outcome period  (2018-08-22 00:00 .. 2018-08-29 00:00)
  RQ2: ITT effect of the four letters on AVERAGE DAILY energy use during the
       eight-week outcome period (2018-08-22 00:00 .. 2018-10-17 00:00)

Model (plan, "Statistical Models"):
    Y_ib = b0 + b1*T_ib + Z'_ib*pi + alpha_b + e_ib
    alpha_b = block FE (development x bedroom group x baseline-missing indicator)
    Z       = baseline average daily energy use (+ baseline-imputed indicator)
    HC2 heteroskedasticity-robust standard errors.

Run:  python3 output/generated_code.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "input" / "raw_data" / "nycha_energy.csv"
OUT = ROOT / "output" / "results.json"

# ----------------------------------------------------------------------------
# 1. Observation windows (plan Table 1)
# ----------------------------------------------------------------------------
PERIODS = {
    "one_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00"), 7.0),
    "eight_week": (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00"), 56.0),
}
BASELINE_START = pd.Timestamp("2018-08-01 00:00")
BASELINE_STOP = pd.Timestamp("2018-08-15 00:00")   # exclusive end of Aug 14
BASELINE_DAYS = 14

MIN_COVERAGE = 0.75          # plan: drop units with <75% of the period observed
BEDROOM_BLOCKS = {           # plan Table 2
    "EF": 1, "02": 1, "03": 1,   # efficiency / studio / 1 bedroom
    "04": 2,                      # 2 bedroom
    "05": 3,                      # 3 bedroom
    "06": 4, "07": 4,             # 4 and 5 bedroom
}
ALPHA = 0.05

# ----------------------------------------------------------------------------
# 2. Load raw 15-minute WEM readings
# ----------------------------------------------------------------------------
raw = pd.read_csv(
    RAW,
    dtype={"bedrooms": "str", "apartment_id": "int64", "development": "int64",
           "treatment": "int64", "is_valid": "int64"},
    parse_dates=["reading_datetime"],
)
raw = raw.sort_values(["apartment_id", "reading_datetime"]).reset_index(drop=True)

# Plan "Data Exclusion": records from malfunctioning sensors are excluded and
# treated exactly like missing data.
valid = raw.loc[raw["is_valid"] == 1].copy()

units = (
    raw.drop_duplicates("apartment_id")
    .loc[:, ["apartment_id", "development", "bedrooms", "treatment"]]
    .set_index("apartment_id")
)
units["bedroom_block"] = units["bedrooms"].map(BEDROOM_BLOCKS)
assert units["bedroom_block"].notna().all(), "unmapped bedroom code"


def period_energy(start: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    """kWh consumed inside [start, stop) using the plan's endpoint rule.

    t0* = first valid reading at/after `start`; t1* = last valid reading at/before
    `stop`.  Observed energy Y* = kwh(t1*) - kwh(t0*) is rescaled to the full
    period, Y = Y* * (T / T*); the resulting average daily use is Y/T = Y*/T*,
    i.e. simply the observed rate per day.  Coverage T*/T is returned so the
    75% rule can be applied.
    """
    s = valid.loc[(valid["reading_datetime"] >= start) & (valid["reading_datetime"] <= stop)]
    g = s.groupby("apartment_id", sort=True)
    first = g.first()          # frame is time-sorted -> earliest valid reading
    last = g.last()            # -> latest valid reading
    days_obs = (last["reading_datetime"] - first["reading_datetime"]).dt.total_seconds() / 86400.0
    kwh_obs = last["cumulative_kwh"] - first["cumulative_kwh"]
    days_total = (stop - start).total_seconds() / 86400.0
    out = pd.DataFrame({
        "t0": first["reading_datetime"],
        "t1": last["reading_datetime"],
        "days_obs": days_obs,
        "days_total": days_total,
        "coverage": days_obs / days_total,
        "kwh_obs": kwh_obs,
        "kwh_total": kwh_obs * (days_total / days_obs),   # Y* x (T/T*)
    })
    out["daily"] = out["kwh_total"] / days_total
    return out


# ----------------------------------------------------------------------------
# 3. Baseline covariate (Aug 1 - Aug 14) with the plan's day-level imputation
# ----------------------------------------------------------------------------
base = valid.loc[(valid["reading_datetime"] >= BASELINE_START) &
                 (valid["reading_datetime"] < BASELINE_STOP)].copy()
base["day"] = base["reading_datetime"].dt.floor("D")
gb = base.groupby(["apartment_id", "day"])
bf, bl = gb.first(), gb.last()
b_days = (bl["reading_datetime"] - bf["reading_datetime"]).dt.total_seconds() / 86400.0
b_daily = pd.DataFrame({"daily": (bl["cumulative_kwh"] - bf["cumulative_kwh"]) / b_days,
                        "coverage": b_days})   # one day = 1.0 day long
b_daily = b_daily.reset_index()

# a baseline day counts as missing when <75% of the day was observed
b_daily["is_missing"] = b_daily["coverage"] < MIN_COVERAGE
b_daily = b_daily.merge(units[["development", "bedrooms"]], left_on="apartment_id", right_index=True)

# impute: mean daily use of units of the same size in the same building that day
# (fallback: same development, any size)
bld_mean = (b_daily.loc[~b_daily["is_missing"]]
            .groupby(["development", "bedrooms", "day"])["daily"].mean().rename("imp_bld"))
dev_mean = (b_daily.loc[~b_daily["is_missing"]]
            .groupby(["development", "day"])["daily"].mean().rename("imp_dev"))
b_daily = b_daily.merge(bld_mean, on=["development", "bedrooms", "day"], how="left")
b_daily = b_daily.merge(dev_mean, on=["development", "day"], how="left")

b_daily["daily_filled"] = np.where(
    b_daily["is_missing"],
    b_daily["imp_bld"].fillna(b_daily["imp_dev"]),
    b_daily["daily"],
)
b_daily["daily_filled"] = b_daily["daily_filled"].fillna(b_daily["daily"])

bl_cov = (b_daily.groupby("apartment_id")
          .agg(baseline_daily=("daily_filled", "mean"),
               baseline_days_missing=("is_missing", "sum"),
               baseline_days_observed=("is_missing", "size")))
bl_cov["baseline_imputed_indicator"] = (bl_cov["baseline_days_missing"] > 0).astype(int)

print(f"baseline: {len(bl_cov)} units, days missing total = "
      f"{int(bl_cov['baseline_days_missing'].sum())}, "
      f"units imputed = {int(bl_cov['baseline_imputed_indicator'].sum())}")

# ----------------------------------------------------------------------------
# 4. Outcome variables and analytic samples
# ----------------------------------------------------------------------------
data = units.join(bl_cov[["baseline_daily", "baseline_imputed_indicator"]], how="left")
coverage_report = {}
for name, (start, stop, _days) in PERIODS.items():
    pe = period_energy(start, stop)
    data[f"avg_daily_kwh_{name}"] = pe["daily"]
    data[f"{name}_coverage"] = pe["coverage"]
    data[f"{name}_in_sample"] = pe["coverage"] >= MIN_COVERAGE
    coverage_report[name] = {
        "units_with_valid_readings": int(pe["coverage"].notna().sum()),
        "min_coverage": round(float(pe["coverage"].min()), 5),
        "mean_coverage": round(float(pe["coverage"].mean()), 5),
        "units_passing_75pct_rule": int((pe["coverage"] >= MIN_COVERAGE).sum()),
        "units_failing_75pct_rule": int((pe["coverage"] < MIN_COVERAGE).sum()),
    }
    print(name, coverage_report[name])

data["block"] = (data["development"].astype(str) + "_" +
                 data["bedroom_block"].astype(str) + "_" +
                 data["baseline_imputed_indicator"].astype(str))

# Block fixed effects absorb any block that contains a single unit: such a unit
# has zero residual degrees of freedom and no within-block treatment contrast.
block_sizes = data.groupby("block")["treatment"].agg(["size", "sum"])
singleton_blocks = block_sizes.index[block_sizes["size"] < 2].tolist()
print("singleton blocks:", singleton_blocks,
      data.index[data["block"].isin(singleton_blocks)].tolist())

data["usable_block"] = ~data["block"].isin(singleton_blocks)
# The baseline-imputation indicator only enters the model if it varies.
indicator_varies = data["baseline_imputed_indicator"].nunique() > 1
print("baseline imputation indicator varies:", indicator_varies)


# ----------------------------------------------------------------------------
# 5. Estimation
# ----------------------------------------------------------------------------
def fit_itt(outcome: str, mask: pd.Series) -> dict:
    d = data.loc[mask].copy()
    if not indicator_varies:
        d["baseline_imputed_indicator"] = 0
    terms = "treatment + baseline_daily" + (" + baseline_imputed_indicator" if indicator_varies else "")
    formula = f"{outcome} ~ {terms} + C(block)"
    model = smf.ols(formula, data=d)
    res = model.fit(cov_type="HC2", use_t=True)

    beta = float(res.params["treatment"])
    se = float(res.bse["treatment"])
    tcrit = float(res.tvalues["treatment"])
    pval = float(res.pvalues["treatment"])
    ci = res.conf_int().loc["treatment"].tolist()
    df_resid = int(res.df_resid)

    ctrl = d.loc[d["treatment"] == 0, outcome]
    trt = d.loc[d["treatment"] == 1, outcome]
    resid_sd = float(np.sqrt(res.mse_resid))
    summary = (
        f"OLS (statsmodels smf.ols) of average daily energy use (kWh/day) on treatment, "
        f"baseline average daily energy use, and block fixed effects "
        f"[development x bedroom block x baseline-imputed indicator]; "
        f"HC2 heteroskedasticity-robust covariance, t-based inference with {df_resid} residual df. "
        f"N={int(res.nobs)} units ({int((d['treatment']==1).sum())} treated, "
        f"{int((d['treatment']==0).sum())} control) in {d['block'].nunique()} blocks; "
        f"R2={res.rsquared:.4f}; residual SD={resid_sd:.3f}; "
        f"baseline coefficient={float(res.params['baseline_daily']):.4f} "
        f"(SE {float(res.bse['baseline_daily']):.4f}); "
        f"unadjusted control mean={ctrl.mean():.3f}, treated mean={trt.mean():.3f}; "
        f"ITT t={tcrit:.2f}."
    )
    return {
        "estimate": beta, "standard_error": se, "p_value": pval,
        "n_analytic": int(res.nobs), "df_resid": df_resid,
        "ci": [float(ci[0]), float(ci[1])],
        "model_summary": summary,
        "control_mean": float(ctrl.mean()),
        "treated_mean": float(trt.mean()),
        "pct_effect": 100.0 * beta / float(ctrl.mean()),
        "r2": float(res.rsquared),
        "n_blocks": int(d["block"].nunique()),
        "n_treated": int((d["treatment"] == 1).sum()),
        "n_control": int((d["treatment"] == 0).sum()),
    }


def make_result(key: str, label: str, outcome: str, mask: pd.Series,
                estimand: str, notes: str) -> dict:
    f = fit_itt(outcome, mask)
    return {
        "outcome": outcome,
        "estimate": round(f["estimate"], 6),
        "standard_error": round(f["standard_error"], 6),
        "p_value": f["p_value"],
        "n_analytic": f["n_analytic"],
        "confidence_interval": [round(f["ci"][0], 6), round(f["ci"][1], 6)],
        "model_summary": f["model_summary"],
        "estimand": estimand,
        "decision_notes": notes,
        # supplementary, non-required context
        "result_id": key,
        "outcome_label": label,
        "units": "kWh per day",
        "derived_from": "cumulative_kwh",
        "treatment_column": "treatment",
        "covariates": ["baseline_daily"] + (["baseline_imputed_indicator"] if indicator_varies else []),
        "fixed_effects": ["development", "bedroom_block"],
        "ci_level": 1 - ALPHA,
        "control_mean": round(f["control_mean"], 4),
        "treated_mean": round(f["treated_mean"], 4),
        "pct_effect_vs_control": round(f["pct_effect"], 2),
        "n_blocks": f["n_blocks"],
        "n_treated": f["n_treated"],
        "n_control": f["n_control"],
    }


common_notes = (
    "Invalid sensor records (is_valid==0) dropped and treated as missing, per plan 'Data Exclusion'. "
    "Period energy = first valid reading at/after period start to last valid reading at/before period end, "
    "rescaled by T/T*; average daily use therefore equals observed kWh / observed days. "
    "Analytic sample restricted to units with >=75% of the outcome period observed (plan rule); "
    "all 196 units pass for both periods (min coverage 99.9%). "
    "Block FE = development x bedroom block x baseline-imputed indicator (plan); one unit was the sole "
    "member of its block (development 7, 3-bedroom) and therefore has no within-block treatment contrast "
    "and was excluded from estimation, leaving 195 units. "
    "The baseline-imputation indicator is constant zero in these data (no unit had <75% of any baseline "
    "day observed), so it is collinear with the intercept and is dropped; blocks reduce to "
    "development x bedroom block. Baseline covariate = mean of the 14 daily baseline rates (Aug 1-14). "
    "HC2 robust SEs with t-based 95% CI (df=residual df) as the plan requests HC2 and two-tailed tests. "
    "No multiple-comparison adjustment (plan). "
)

results = []
for key, label in [("one_week", "one week (2018-08-22 to 2018-08-28)"),
                   ("eight_week", "eight weeks (2018-08-22 to 2018-10-16)")]:
    outcome = f"avg_daily_kwh_{key}"
    mask = data[f"{key}_in_sample"] & data["usable_block"]
    n_pass = int((data[f"{key}_in_sample"]).sum())
    results.append(make_result(
        key=f"primary_itt_{key}",
        label=label,
        outcome=outcome,
        mask=mask,
        estimand=(f"Primary ITT effect of being mailed the energy-feedback letter(s) on average daily "
                  f"energy use (kWh/day) during the {label.replace('-', '/')} outcome period, "
                  f"among units observed for >=75% of that period."),
        notes=(f"Primary confirmatory estimand (plan RQ{'1' if key=='one_week' else '2'}). " +
               f"{n_pass} units met the 75% coverage rule; 1 singleton-block unit dropped, so n_analytic="
               f"{int(mask.sum())}. " + common_notes +
               "Point estimate is in kWh/day; a negative value means treated units used less energy."),
    ))

# ----------------------------------------------------------------------------
# 6. Sensitivity: common analytic sample for both primary outcomes (plan)
# ----------------------------------------------------------------------------
common_mask = data["one_week_in_sample"] & data["eight_week_in_sample"] & data["usable_block"]
for key, label in [("one_week", "one week (2018-08-22 to 2018-08-28)"),
                   ("eight_week", "eight weeks (2018-08-22 to 2018-10-16)")]:
    results.append(make_result(
        key=f"sensitivity_common_sample_{key}",
        label=label,
        outcome=f"avg_daily_kwh_{key}",
        mask=common_mask,
        estimand=(f"Sensitivity: primary ITT effect on average daily energy use (kWh/day) during the "
                  f"{label.replace('-', '/')} period, estimated on the common analytic sample "
                  f"(units observed >=75% in BOTH outcome periods)."),
        notes=("Plan-specified sensitivity ('the analytic sample will be adjusted such that the sample "
               "includes the same units for both primary research questions'). In these data every unit "
               f"passes both coverage rules, so the common sample equals the primary sample "
               f"(n_analytic={int(common_mask.sum())}) and the estimate is unchanged. " + common_notes),
    ))

# ----------------------------------------------------------------------------
# 7. Write results
# ----------------------------------------------------------------------------
for r in results:
    print(f"{r['result_id']:40s} est={r['estimate']:+.3f} se={r['standard_error']:.3f} "
          f"p={r['p_value']:.3g} n={r['n_analytic']} CI={r['confidence_interval']}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(results, fh, indent=2, allow_nan=False)
print("wrote", OUT)
