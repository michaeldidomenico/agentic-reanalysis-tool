import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0025/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Calculate average daily energy use for one week and eight week periods
# Convert kWh to average daily use by dividing by number of days
# One week: 7 days, Eight week: 56 days
df['avg_daily_week1'] = df['week1_kwh'] / 7.0
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare data for analysis by removing missing outcomes
# For one-week analysis, we need avg_daily_week1
# For eight-week analysis, we need avg_daily_week8
df_one_week = df.dropna(subset=['avg_daily_week1'])
df_eight_week = df.dropna(subset=['avg_daily_week8'])

# Define function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare variables for regression
    y = df_subset[outcome_var]
    treatment = df_subset['treatment']
    baseline = df_subset['baseline_kwh']
    # Create indicator for missing baseline (but all baseline data appears to be complete)
    missing_baseline = df_subset['baseline_kwh'].isnull().astype(int)
    
    # Create block dummies
    blocks = pd.get_dummies(df_subset['block'], prefix='block')
    
    # Combine all regressors
    X = pd.concat([treatment, baseline, blocks], axis=1)
    
    # Remove intercept for block fixed effects
    model = OLS(y, X)
    
    # Fit model
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Number of observations
    n_obs = len(df_subset)
    
    # Model summary
    model_summary = f"OLS regression with {len(blocks.columns)} block fixed effects"
    
    # Decision notes
    decision_notes = [
        f"Estimand: {estimand_name}",
        "Model includes treatment indicator, baseline energy use, and block fixed effects",
        "Robust standard errors (HC2) used"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
results = []

# One-week outcome
result_one_week = run_regression(df_one_week, 'avg_daily_week1', 'Average daily energy use reduction in one week')
results.append(result_one_week)

# Eight-week outcome  
result_eight_week = run_regression(df_eight_week, 'avg_daily_week8', 'Average daily energy use reduction in eight weeks')
results.append(result_eight_week)

# Print results as JSON
print(json.dumps(results, indent=2))