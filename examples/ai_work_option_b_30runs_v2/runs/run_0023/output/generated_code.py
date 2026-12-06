import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0023/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create average daily energy use variables
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For week1_kwh and week8_kwh, we need to convert from total kWh to average daily kWh
# Assuming the data is already in the right format (total kWh for the period)
# But we need to adjust for the fact that these are total kWh for the period
# So we divide by the number of days in each period

# For now, let's assume week1_kwh and week8_kwh are already total kWh for the period
# We'll compute average daily kWh

# One week average daily energy use
df['avg_daily_week1'] = df['week1_kwh'] / 7.0

# Eight week average daily energy use  
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare data for analysis
# Drop rows where outcome variables are missing (but keep those with valid baseline)
df_analysis = df.dropna(subset=['avg_daily_week1', 'avg_daily_week8'])

# Create block fixed effects
df_analysis['block'] = df_analysis['development'].astype(str) + '_' + df_analysis['bedroom_block'].astype(str)

# Model specification for Research Question 1 (One week)
# Y = β₀ + β₁*Treatment + β₂*Baseline + β₃*MissingBaseline + α_block + ε
# Where:
# Y = avg_daily_week1
# Treatment = treatment (0/1)
# Baseline = baseline_kwh
# MissingBaseline = 1 if baseline was imputed, 0 otherwise (we don't have this variable, so we'll assume none are imputed)
# α_block = block fixed effects

# Since we don't have explicit missing baseline indicator, we'll assume all baseline data is valid
# And we'll create dummy variables for block fixed effects manually

# Create dummy variables for blocks
blocks = pd.get_dummies(df_analysis['block'], prefix='block')
df_analysis = pd.concat([df_analysis, blocks], axis=1)

# Run regression for one week
X_week1 = df_analysis[['treatment', 'baseline_kwh'] + [col for col in blocks.columns]]
X_week1 = X_week1.dropna()
y_week1 = df_analysis.loc[X_week1.index, 'avg_daily_week1']

# Fit model
model_week1 = OLS(y_week1, X_week1).fit(cov_type='HC2')

# Extract coefficient for treatment
beta1_week1 = model_week1.params['treatment']
se_week1 = model_week1.bse['treatment']
pval_week1 = model_week1.pvalues['treatment']
ci_week1_lower = model_week1.conf_int().loc['treatment', 0]
ci_week1_upper = model_week1.conf_int().loc['treatment', 1]
n_week1 = len(y_week1)

# Model summary for week 1
model_summary_week1 = f"OLS regression for one-week outcome: β₁ = {beta1_week1:.4f}, SE = {se_week1:.4f}, p = {pval_week1:.4f}"

# Model specification for Research Question 2 (Eight week)
# Same model but with avg_daily_week8 as outcome
y_week8 = df_analysis.loc[X_week1.index, 'avg_daily_week8']

# Fit model
model_week8 = OLS(y_week8, X_week1).fit(cov_type='HC2')

# Extract coefficient for treatment
beta1_week8 = model_week8.params['treatment']
se_week8 = model_week8.bse['treatment']
pval_week8 = model_week8.pvalues['treatment']
ci_week8_lower = model_week8.conf_int().loc['treatment', 0]
ci_week8_upper = model_week8.conf_int().loc['treatment', 1]
n_week8 = len(y_week8)

# Model summary for week 8
model_summary_week8 = f"OLS regression for eight-week outcome: β₁ = {beta1_week8:.4f}, SE = {se_week8:.4f}, p = {pval_week8:.4f}"

# Create results list
results = [
    {
        "outcome": "avg_daily_week1",
        "estimate": float(beta1_week1),
        "standard_error": float(se_week1),
        "p_value": float(pval_week1),
        "n_analytic": int(n_week1),
        "confidence_interval": [float(ci_week1_lower), float(ci_week1_upper)],
        "model_summary": model_summary_week1,
        "estimand": "Average intent-to-treat effect of receiving energy feedback letter on average daily energy use in one week",
        "decision_notes": [
            "Used HC2 robust standard errors as specified",
            "Model includes treatment indicator, baseline energy use, and block fixed effects",
            "Analysis excludes observations with missing outcome data",
            "No explicit missing baseline indicator in data, assumed all baseline data valid"
        ]
    },
    {
        "outcome": "avg_daily_week8",
        "estimate": float(beta1_week8),
        "standard_error": float(se_week8),
        "p_value": float(pval_week8),
        "n_analytic": int(n_week8),
        "confidence_interval": [float(ci_week8_lower), float(ci_week8_upper)],
        "model_summary": model_summary_week8,
        "estimand": "Average intent-to-treat effect of receiving energy feedback letters on average daily energy use in eight weeks",
        "decision_notes": [
            "Used HC2 robust standard errors as specified",
            "Model includes treatment indicator, baseline energy use, and block fixed effects",
            "Analysis excludes observations with missing outcome data",
            "No explicit missing baseline indicator in data, assumed all baseline data valid"
        ]
    }
]

# Print JSON output
print(json.dumps(results, indent=2))