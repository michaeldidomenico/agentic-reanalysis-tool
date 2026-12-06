import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0017/input/raw_data/hud_energy.xlsx')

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

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to compute average daily energy use
def compute_avg_daily_energy(kwh_col, valid_col, period_days):
    # Only consider valid records
    mask = df[valid_col] == 1
    df_subset = df[mask].copy()
    
    # Calculate average daily energy use
    avg_daily = df_subset[kwh_col] / period_days
    
    return avg_daily

# Prepare outcome variables
# One week period: 7 days
df['avg_daily_week1'] = compute_avg_daily_energy('week1_kwh', 'valid_week1', 7)

# Eight week period: 56 days  
df['avg_daily_week8'] = compute_avg_daily_energy('week8_kwh', 'valid_week8', 56)

# Define the regression model function
def run_regression(outcome_var, treatment_var, block_vars, baseline_var, missing_baseline_var):
    # Create model dataframe
    model_df = df[[outcome_var, treatment_var, baseline_var, missing_baseline_var] + block_vars].copy()
    
    # Drop rows with missing outcome or treatment
    model_df = model_df.dropna(subset=[outcome_var, treatment_var])
    
    # Add intercept
    model_df['intercept'] = 1
    
    # Prepare variables for regression
    y = model_df[outcome_var]
    X = model_df[['intercept', treatment_var, baseline_var, missing_baseline_var] + block_vars]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Confidence interval
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Number of observations
    n_obs = len(model_df)
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}. Treatment variable: {treatment_var}"
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average Intent to Treat Effect",
        "decision_notes": [
            "Used HC2 robust standard errors as specified.",
            "Included block fixed effects (development x bedroom group).",
            "Included baseline energy use and missing baseline indicator as covariates.",
            "Excluded observations with missing outcome or treatment variables."
        ]
    }

# Run regressions for both research questions
# Research Question 1: One week effect
result1 = run_regression(
    outcome_var='avg_daily_week1',
    treatment_var='treatment',
    block_vars=['block'],
    baseline_var='baseline_kwh',
    missing_baseline_var='valid_week1'
)

# Research Question 2: Eight week effect
result2 = run_regression(
    outcome_var='avg_daily_week8',
    treatment_var='treatment',
    block_vars=['block'],
    baseline_var='baseline_kwh',
    missing_baseline_var='valid_week8'
)

# Output results as JSON array
results = [result1, result2]
print(json.dumps(results, indent=2))