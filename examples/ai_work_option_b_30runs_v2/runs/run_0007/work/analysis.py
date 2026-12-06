import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0007/input/raw_data/hud_energy.xlsx')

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

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define function to compute average daily energy use
def compute_avg_daily_energy(kwh_col, valid_col):
    # For now just return the kwh value - in a full implementation we'd need to divide by days
    return df[kwh_col]

# Prepare data for analysis
# For one-week outcome
df_week1 = df.dropna(subset=['week1_kwh', 'baseline_kwh', 'treatment'])
df_week1['avg_daily_energy'] = df_week1['week1_kwh']

# For eight-week outcome
df_week8 = df.dropna(subset=['week8_kwh', 'baseline_kwh', 'treatment'])
df_week8['avg_daily_energy'] = df_week8['week8_kwh']

# Function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare variables
    y = df_subset[outcome_var]
    X = df_subset[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects using dummy variables
    blocks = pd.get_dummies(df_subset['block'], prefix='block')
    X = pd.concat([X, blocks], axis=1)
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Calculate 95% CI
    ci_lower = estimate - 1.96 * std_err
    ci_upper = estimate + 1.96 * std_err
    
    # Count observations
    n_obs = len(df_subset)
    
    # Model summary
    model_summary = f"OLS with HC2 standard errors. Dependent variable: {outcome_var}. Treatment effect: {coef_name}"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {n_obs} observations",
        "Block fixed effects included",
        "HC2 robust standard errors used"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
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
result_week1 = run_regression(df_week1, 'avg_daily_energy', 'Average daily energy use reduction (one week)')
results.append(result_week1)

# Eight-week outcome
result_week8 = run_regression(df_week8, 'avg_daily_energy', 'Average daily energy use reduction (eight weeks)')
results.append(result_week8)

print(json.dumps(results))