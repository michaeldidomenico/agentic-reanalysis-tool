import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs/runs/run_0004/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:  # 2 bedroom
        return 2
    elif row['bedrooms'] == 4:  # 3 bedroom
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to calculate average daily energy use
def calc_avg_daily_energy(kwh_col, days):
    return kwh_col / days

# Define outcome periods
one_week_days = 7
eight_week_days = 56

# Calculate average daily energy use for one week and eight week outcomes
df['avg_daily_week1'] = calc_avg_daily_energy(df['week1_kwh'], one_week_days)
df['avg_daily_week8'] = calc_avg_daily_energy(df['week8_kwh'], eight_week_days)

# Prepare for modeling - drop missing values in key variables
# For one week analysis, we need avg_daily_week1, treatment, baseline_kwh, block
df_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh', 'block'])

# For eight week analysis, we need avg_daily_week8, treatment, baseline_kwh, block
df_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh', 'block'])

# Create model formula components
# Model: Y = beta0 + beta1*Treatment + beta2*Baseline + alpha_block + epsilon

# One week analysis
X_week1 = pd.DataFrame({
    'treatment': df_week1['treatment'],
    'baseline': df_week1['baseline_kwh']
})

# Add block fixed effects using dummy variables
blocks_week1 = pd.get_dummies(df_week1['block'], prefix='block')
X_week1 = pd.concat([X_week1, blocks_week1], axis=1)

# Add constant term
X_week1 = sm.add_constant(X_week1)

y_week1 = df_week1['avg_daily_week1']

# Fit OLS model
model_week1 = OLS(y_week1, X_week1)
results_week1 = model_week1.fit(cov_type='HC2')

# Extract coefficients
coef_week1 = results_week1.params['treatment']
se_week1 = results_week1.bse['treatment']
pval_week1 = results_week1.pvalues['treatment']
ci_week1 = results_week1.conf_int().loc['treatment']

# Eight week analysis
X_week8 = pd.DataFrame({
    'treatment': df_week8['treatment'],
    'baseline': df_week8['baseline_kwh']
})

# Add block fixed effects using dummy variables
blocks_week8 = pd.get_dummies(df_week8['block'], prefix='block')
X_week8 = pd.concat([X_week8, blocks_week8], axis=1)

# Add constant term
X_week8 = sm.add_constant(X_week8)

y_week8 = df_week8['avg_daily_week8']

# Fit OLS model
model_week8 = OLS(y_week8, X_week8)
results_week8 = model_week8.fit(cov_type='HC2')

# Extract coefficients
coef_week8 = results_week8.params['treatment']
se_week8 = results_week8.bse['treatment']
pval_week8 = results_week8.pvalues['treatment']
ci_week8 = results_week8.conf_int().loc['treatment']

# Create result objects
result_objects = [
    {
        "outcome": "avg_daily_week1",
        "estimate": float(coef_week1),
        "standard_error": float(se_week1),
        "p_value": float(pval_week1),
        "n_analytic": int(len(df_week1)),
        "confidence_interval": [float(ci_week1[0]), float(ci_week1[1])],
        "model_summary": str(results_week1.summary()),
        "estimand": "Average intent-to-treat effect of receiving energy feedback letter on average daily energy use in one week",
        "decision_notes": [
            "Used HC2 robust standard errors to account for heteroskedasticity",
            "Model includes block fixed effects (development x bedroom group)",
            "Included baseline energy use as covariate to improve precision"
        ]
    },
    {
        "outcome": "avg_daily_week8",
        "estimate": float(coef_week8),
        "standard_error": float(se_week8),
        "p_value": float(pval_week8),
        "n_analytic": int(len(df_week8)),
        "confidence_interval": [float(ci_week8[0]), float(ci_week8[1])],
        "model_summary": str(results_week8.summary()),
        "estimand": "Average intent-to-treat effect of receiving energy feedback letters on average daily energy use in eight weeks",
        "decision_notes": [
            "Used HC2 robust standard errors to account for heteroskedasticity",
            "Model includes block fixed effects (development x bedroom group)",
            "Included baseline energy use as covariate to improve precision"
        ]
    }
]

# Print results as JSON
print(json.dumps(result_objects, indent=2))