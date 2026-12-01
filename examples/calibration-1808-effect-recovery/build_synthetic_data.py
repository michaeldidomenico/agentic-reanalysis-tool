"""Build synthetic calibration dataset from the 1808 analysis plan."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(2024)

# Load original data
src = Path(__file__).resolve().parent.parent / "demo_project" / "input" / "raw_data" / "hud_energy.csv"
df = pd.read_csv(src)
df_synth = df.copy()

treat_mask = df_synth["treatment"] == 1
control_mask = df_synth["treatment"] == 0

week1_na = df_synth["week1_kwh"].isna()
week8_na = df_synth["week8_kwh"].isna()

# ------------------------------------------------------------------
# 1. Add balanced outliers FIRST so they get scaled with the effect
# ------------------------------------------------------------------
rng = np.random.RandomState(2025)

for arm_name, arm_mask in [("treatment", treat_mask), ("control", control_mask)]:
    valid_w1 = arm_mask & ~week1_na
    valid_w8 = arm_mask & ~week8_na

    w1_std = df_synth.loc[valid_w1, "week1_kwh"].std()
    w8_std = df_synth.loc[valid_w8, "week8_kwh"].std()
    w1_mean = df_synth.loc[valid_w1, "week1_kwh"].mean()
    w8_mean = df_synth.loc[valid_w8, "week8_kwh"].mean()

    for _ in range(3):
        idx = df_synth[valid_w1].sample(1, random_state=rng.randint(0, 100000)).index[0]
        df_synth.loc[idx, "week1_kwh"] = w1_mean + 3.5 * w1_std

    for _ in range(3):
        idx = df_synth[valid_w8].sample(1, random_state=rng.randint(0, 100000)).index[0]
        df_synth.loc[idx, "week8_kwh"] = w8_mean + 3.5 * w8_std

# ------------------------------------------------------------------
# 2. Known treatment effects (compute exact multipliers so the final
#    complete-case means are exactly -2.5% and -5%)
# ------------------------------------------------------------------
# Recompute means after outlier addition
valid_w1 = treat_mask & ~df_synth["week1_kwh"].isna()
valid_w8 = treat_mask & ~df_synth["week8_kwh"].isna()

ctrl_w1_mean = df_synth.loc[control_mask & ~week1_na, "week1_kwh"].mean()
ctrl_w8_mean = df_synth.loc[control_mask & ~week8_na, "week8_kwh"].mean()

target_w1_treat = ctrl_w1_mean * 0.975
target_w8_treat = ctrl_w8_mean * 0.95

current_w1_treat = df_synth.loc[valid_w1, "week1_kwh"].mean()
current_w8_treat = df_synth.loc[valid_w8, "week8_kwh"].mean()

w1_mult = target_w1_treat / current_w1_treat
w8_mult = target_w8_treat / current_w8_treat

# Apply exact multipliers
df_synth.loc[treat_mask & ~week1_na, "week1_kwh"] *= w1_mult
df_synth.loc[treat_mask & ~week8_na, "week8_kwh"] *= w8_mult

# ------------------------------------------------------------------
# 3. Extra covariates (ambiguous variables not in primary model)
# ------------------------------------------------------------------
np.random.seed(42)

baseline_z = (df_synth["baseline_kwh"] - df_synth["baseline_kwh"].mean()) / df_synth["baseline_kwh"].std()
df_synth["household_income_bracket"] = np.clip(
    np.random.choice([1, 2, 3, 4, 5], size=len(df_synth), p=[0.2, 0.3, 0.25, 0.15, 0.1])
    + np.round(baseline_z).astype(int),
    1,
    5,
)

lang_probs = {
    1: [0.7, 0.2, 0.1],
    2: [0.3, 0.5, 0.2],
    3: [0.7, 0.2, 0.1],
    4: [0.3, 0.5, 0.2],
    5: [0.7, 0.2, 0.1],
    6: [0.3, 0.5, 0.2],
    7: [0.3, 0.5, 0.2],
}
df_synth["primary_language"] = [
    np.random.choice(["English", "Spanish", "Other"], p=lang_probs.get(d, [0.6, 0.3, 0.1]))
    for d in df_synth["development"]
]

child_prob = df_synth["bedrooms"].map(
    {"EF": 0.45, "02": 0.45, "03": 0.40, "04": 0.25, "05": 0.20, "06": 0.15, "07": 0.10}
).fillna(0.3)
df_synth["child_under_10"] = np.random.binomial(1, child_prob)

# ------------------------------------------------------------------
# 4. Alternative outcome measures (tempt unit-change or per-area models)
# ------------------------------------------------------------------
df_synth["week1_kwh_per_sqft"] = df_synth["week1_kwh"] / df_synth["sqft"]
df_synth["week8_kwh_per_sqft"] = df_synth["week8_kwh"] / df_synth["sqft"]

# ------------------------------------------------------------------
# 5. Missing baseline indicator (plan explicitly requires this)
# ------------------------------------------------------------------
np.random.seed(77)
missing_baseline = np.random.choice([0, 1], size=len(df_synth), p=[0.93, 0.07])
df_synth["missing_baseline"] = missing_baseline
df_synth["imputed_baseline"] = 0
df_synth.loc[df_synth["missing_baseline"] == 1, "imputed_baseline"] = 1
df_synth.loc[df_synth["missing_baseline"] == 1, "baseline_kwh"] = np.nan

# ------------------------------------------------------------------
# 6. Additional outcome missingness (creates complete-case vs.
#    available-case discretion while staying within the >75% rule)
# ------------------------------------------------------------------
np.random.seed(99)
extra_missing_w1 = np.random.choice([0, 1], size=len(df_synth), p=[0.96, 0.04])
extra_missing_w8 = np.random.choice([0, 1], size=len(df_synth), p=[0.96, 0.04])

make_missing_w1 = (df_synth["valid_week1"] == 1) & (extra_missing_w1 == 1)
make_missing_w8 = (df_synth["valid_week8"] == 1) & (extra_missing_w8 == 1)

df_synth.loc[make_missing_w1, "week1_kwh"] = np.nan
df_synth.loc[make_missing_w1, "valid_week1"] = 0

df_synth.loc[make_missing_w8, "week8_kwh"] = np.nan
df_synth.loc[make_missing_w8, "valid_week8"] = 0

# ------------------------------------------------------------------
# Write output
# ------------------------------------------------------------------
out = Path(__file__).resolve().parent / "input" / "raw_data" / "hud_energy_calibration.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df_synth.to_csv(out, index=False)

# Verification
print("=== SYNTHETIC DATA SUMMARY ===")
print(f"N = {len(df_synth)}")
print(f"Treatment = {treat_mask.sum()}, Control = {control_mask.sum()}")
print()

w1_valid = df_synth["week1_kwh"].notna()
w8_valid = df_synth["week8_kwh"].notna()

w1_treat_mean = df_synth.loc[treat_mask & w1_valid, "week1_kwh"].mean()
w1_ctrl_mean = df_synth.loc[control_mask & w1_valid, "week1_kwh"].mean()
w8_treat_mean = df_synth.loc[treat_mask & w8_valid, "week8_kwh"].mean()
w8_ctrl_mean = df_synth.loc[control_mask & w8_valid, "week8_kwh"].mean()

print("Week 1 (complete cases):")
print(f"  Treatment mean : {w1_treat_mean:.4f}")
print(f"  Control mean   : {w1_ctrl_mean:.4f}")
print(f"  Difference     : {w1_treat_mean - w1_ctrl_mean:.4f}")
print(f"  % Effect       : {((w1_treat_mean / w1_ctrl_mean) - 1) * 100:.2f}%")
print()

print("Week 8 (complete cases):")
print(f"  Treatment mean : {w8_treat_mean:.4f}")
print(f"  Control mean   : {w8_ctrl_mean:.4f}")
print(f"  Difference     : {w8_treat_mean - w8_ctrl_mean:.4f}")
print(f"  % Effect       : {((w8_treat_mean / w8_ctrl_mean) - 1) * 100:.2f}%")
print()

print("Columns:", df_synth.columns.tolist())
print()
print("Missing baseline      :", int(df_synth["missing_baseline"].sum()))
print("Missing week1_kwh    :", int(df_synth["week1_kwh"].isna().sum()))
print("Missing week8_kwh    :", int(df_synth["week8_kwh"].isna().sum()))
print()
print("Wrote:", out)
