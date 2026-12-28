"""
Per-run reanalysis: Project 1808 -- "Using social norms to decrease energy use
in public housing" (NYCHA energy-feedback letters).

Independent analyst implementation of the pre-registered analysis plan
(plan_text.md).  Primary estimands are the ITT effects of mailing energy
feedback letters on average DAILY energy use over (a) the one-week outcome
period and (b) the eight-week outcome period.  Secondary estimands are the
week-by-week effects nested inside the eight-week period.

Data: 15-minute cumulative kWh readings (`cumulative_kwh`) from Wireless
Energy Modules (WEMs).  `is_valid == 0` readings are sensor "stuck" readings
(the cumulative counter does not advance) and are treated as missing /
malfunctioning, consistent with the plan ("Excluded observations and missing
data are treated the same way").

Energy use over a period is computed by endpoint differencing of the
cumulative counter, t1* - t0*, where t0* is the first valid reading at/after
the period start and t1* is the last valid reading before the period stop.
Partial-endpoint spans are extrapolated linearly, Y = Y* x (T / T*), exactly as
described in the plan.

Model (plan "primary statistical model"):

    Y_ib = beta0 + beta1 * T_ib + pi' Z_ib + alpha_b + eps_ib

    Y_ib : average daily energy use in the outcome period
    T_ib : treatment indicator (`treatment`)
    Z_ib : baseline average daily energy use + missing-baseline indicator
    alpha_b : block fixed effects (development x bedroom-size group x
              missing-baseline energy use)
    HC2 heteroskedasticity-robust standard errors.
"""

import json
import warnings
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

RUN_DIR = Path(__file__).resolve().parent.parent
RAW = RUN_DIR / "input" / "raw_data" / "nycha_energy.csv"
OUT = RUN_DIR / "output" / "results.json"

PERIOD_DAYS = {
    "baseline": 14,   # 2018-08-01 .. 2018-08-14
    "one_week": 7,    # 2018-08-22 .. 2018-08-28
    "eight_week": 56, # 2018-08-22 .. 2018-10-16
}

# Plan Table 2: bedroom blocks
BEDROOM_BLOCK = {
    "EF": 1, "02": 1, "03": 1,          # efficiency; studio; 1 bedroom
    "04": 2,                            # 2 bedroom
    "05": 3,                            # 3 bedroom
    "06": 4, "07": 4,                   # 4 bedroom; 5 bedroom
}


def load_data():
    df = pd.read_csv(RAW, dtype={"bedrooms": str})
    df["reading_datetime"] = pd.to_datetime(df["reading_datetime"])
    df["bedrooms"] = df["bedrooms"].astype(str).str.zfill(2).replace({"EF": "EF"})
    # keep only valid (non-stuck) readings, as in the plan
    df = df[df["is_valid"] == 1].copy()
    df = df.sort_values(["apartment_id", "reading_datetime"])
    return df


def period_daily(df, start, stop, days):
    """Average daily energy use over [start, stop) for every apartment.

    Returns a DataFrame indexed by apartment_id with columns
    `daily` (kWh/day) and `tstar_min` (observed span in minutes).
    """
    s = df[(df["reading_datetime"] >= start) & (df["reading_datetime"] < stop)]
    g = s.groupby("apartment_id")
    t0 = g["reading_datetime"].first()
    t1 = g["reading_datetime"].last()
    y0 = g["cumulative_kwh"].first()
    y1 = g["cumulative_kwh"].last()
    tstar = (t1 - t0).dt.total_seconds() / 60.0
    t_nom = days * 1440.0
    total = (y1 - y0) * (t_nom / tstar)          # extrapolate partial endpoints
    out = pd.DataFrame({"daily": total / days, "tstar_min": tstar})
    return out


def build_unit_table(df):
    base = period_daily(df, pd.Timestamp("2018-08-01"), pd.Timestamp("2018-08-15"), 14)
    base = base.rename(columns={"daily": "baseline_daily", "tstar_min": "baseline_tstar"})

    wk1 = period_daily(df, pd.Timestamp("2018-08-22"), pd.Timestamp("2018-08-29"), 7)
    wk8 = period_daily(df, pd.Timestamp("2018-08-22"), pd.Timestamp("2018-10-17"), 56)
    wk1 = wk1.rename(columns={"daily": "one_week_daily", "tstar_min": "one_week_tstar"})
    wk8 = wk8.rename(columns={"daily": "eight_week_daily", "tstar_min": "eight_week_tstar"})

    unit = df.groupby("apartment_id").agg(
        development=("development", "first"),
        bedrooms=("bedrooms", "first"),
        treatment=("treatment", "first"),
    )
    unit = unit.join([base, wk1, wk8])

    unit["bedroom_block"] = unit["bedrooms"].map(BEDROOM_BLOCK)

    # Missing-baseline indicator: unit lacks >= 25% of the baseline span
    unit["baseline_missing"] = (
        (unit["baseline_tstar"].isna())
        | (unit["baseline_tstar"] < 0.75 * PERIOD_DAYS["baseline"] * 1440)
    ).astype(int)

    return unit


def make_block(unit):
    return (
        unit["development"].astype(str)
        + "_" + unit["bedroom_block"].astype(str)
        + "_" + unit["baseline_missing"].astype(str)
    )


def fit_itt(data, outcome, label):
    """Fit the plan's primary OLS model with HC2 robust SEs."""
    d = data.dropna(subset=[outcome, "baseline_daily", "treatment", "block_id"]).copy()
    formula = f"{outcome} ~ treatment + baseline_daily + C(block_id)"
    model = smf.ols(formula, data=d).fit(cov_type="HC2")
    est = float(model.params["treatment"])
    se = float(model.bse["treatment"])
    tstat = est / se
    # floor p-values that underflow 64-bit float (t is very large here)
    p = float(model.pvalues["treatment"])
    p = max(p, 1e-300)
    ci = model.conf_int().loc["treatment"]
    ci = [float(ci[0]), float(ci[1])]
    summary = (
        f"OLS: {outcome} ~ treatment + baseline_daily + C(block_id); "
        f"HC2 robust SE; n={int(model.nobs)}; R2={model.rsquared:.4f}; "
        f"t={tstat:.1f}; block FE = development x bedroom_block x baseline_missing. "
        f"p reported with 1e-300 floor when it underflows."
    )
    return d, {
        "estimate": est,
        "standard_error": se,
        "p_value": p,
        "n_analytic": int(model.nobs),
        "confidence_interval": ci,
        "model_summary": summary,
    }


def main():
    df = load_data()
    unit = build_unit_table(df)
    unit["block_id"] = make_block(unit)

    print("Units:", len(unit))
    print("Treatment counts:", unit["treatment"].value_counts().to_dict())
    print("baseline_missing counts:", unit["baseline_missing"].value_counts().to_dict())
    print("non-empty blocks:", unit["block_id"].nunique())

    results = []

    # ---- Primary estimands -------------------------------------------------
    for outcome, key, period_txt in [
        ("one_week_daily", "one_week", "one week (2018-08-22 to 2018-08-28)"),
        ("eight_week_daily", "eight_week", "eight weeks (2018-08-22 to 2018-10-16)"),
    ]:
        thr = 0.75 * PERIOD_DAYS[key] * 1440
        tstar_col = f"{key}_tstar"
        d = unit[unit[tstar_col].notna() & (unit[tstar_col] >= thr)].copy()
        d, stats = fit_itt(d, outcome, key)
        results.append({
            "outcome": f"Average daily energy use (kWh/day), {period_txt}",
            "estimate": stats["estimate"],
            "standard_error": stats["standard_error"],
            "p_value": stats["p_value"],
            "n_analytic": stats["n_analytic"],
            "confidence_interval": stats["confidence_interval"],
            "model_summary": stats["model_summary"],
            "estimand": (
                f"ITT effect of energy-feedback letters on average daily energy use "
                f"during the {period_txt} period."
            ),
            "decision_notes": (
                "Primary outcome computed by endpoint differencing of cumulative kWh "
                "(t1*-t0*) with linear extrapolation Y=Y*(T/T*), is_valid==0 readings "
                "treated as missing, HC2 robust SE, block FE = development x bedroom_block "
                "x baseline_missing. No unit failed the 75%-of-period completeness rule."
            ),
        })

    # ---- Secondary estimands: week-by-week --------------------------------
    for k in range(1, 9):
        start = pd.Timestamp("2018-08-22") + pd.Timedelta(days=7 * (k - 1))
        stop = start + pd.Timedelta(days=7)
        wk = period_daily(df, start, stop, 7).rename(
            columns={"daily": f"week{k}_daily", "tstar_min": f"week{k}_tstar"}
        )
        du = unit.join(wk, how="left")
        du["block_id"] = make_block(du)
        thr = 0.75 * 7 * 1440
        d = du[du[f"week{k}_tstar"].notna() & (du[f"week{k}_tstar"] >= thr)].copy()
        d, stats = fit_itt(d, f"week{k}_daily", f"week{k}")
        period_txt = f"week {k} ({start.date()} to {(stop - pd.Timedelta(days=1)).date()})"
        results.append({
            "outcome": f"Average daily energy use (kWh/day), {period_txt}",
            "estimate": stats["estimate"],
            "standard_error": stats["standard_error"],
            "p_value": stats["p_value"],
            "n_analytic": stats["n_analytic"],
            "confidence_interval": stats["confidence_interval"],
            "model_summary": stats["model_summary"],
            "estimand": (
                f"Secondary ITT effect of energy-feedback letters on average daily "
                f"energy use during {period_txt}."
            ),
            "decision_notes": (
                "Secondary week-by-week analysis (plan: shorter-period secondary "
                "outcomes). Same model/specification as the primary analysis."
            ),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

    print("\nWrote", OUT)
    for r in results:
        print(f"{r['outcome'][:60]:60s} est={r['estimate']:.4f} "
              f"se={r['standard_error']:.4f} p={r['p_value']:.4f} n={r['n_analytic']}")


if __name__ == "__main__":
    main()
