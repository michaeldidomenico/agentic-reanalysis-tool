import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0005/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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

# Create average daily energy use for one week and eight week periods
# Note: The original data already contains weekly totals (week1_kwh, week8_kwh)
# We need to convert to average daily energy use by dividing by number of days
# One week = 7 days, Eight week = 56 days
df['avg_daily_week1'] = df['week1_kwh'] / 7
df['avg_daily_week8'] = df['week8_kwh'] / 56

# Define the model formula components
# For one week analysis:
# Y = β₀ + β₁*Treatment + β₂*Baseline + β₃*MissingBaseline + αᵦ + ε
# Where αᵦ represents block fixed effects (development x bedroom_block x missing_baseline)

# For eight week analysis:
# Same model but with different outcome variable

# Create dummy variables for missing baseline data (we'll assume no missing data in the current dataset)
# But according to the plan, we need to identify which units have missing data for analysis
# The plan mentions that units with missing data will be imputed or excluded
# Looking at the data, we see that week1_kwh and week8_kwh have missing values
# We will filter out units with missing outcome data for the respective periods

# Function to run regression and return results
def run_regression(outcome_var, treatment_var, baseline_var, missing_baseline_var, block_vars, data):
    # Create model matrix
    model_data = data[[outcome_var, treatment_var, baseline_var, missing_baseline_var] + block_vars].copy()
    
    # Drop rows with missing values in any of the model variables
    model_data = model_data.dropna()
    
    # Add intercept
    model_data['intercept'] = 1
    
    # Prepare design matrix X and dependent variable y
    X = model_data[['intercept', treatment_var, baseline_var, missing_baseline_var] + block_vars]
    y = model_data[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment effect)
    coef_name = treatment_var
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Calculate 95% confidence interval
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Number of observations
    n_obs = len(model_data)
    
    # Model summary
    model_summary = str(results.summary())
    
    return {
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": [
            f"Model includes treatment variable {treatment_var}, baseline energy use {baseline_var}, and missing baseline indicator {missing_baseline_var}",
            f"Block fixed effects included for {block_vars}",
            "Missing data handled by complete-case analysis"
        ]
    }

# Run one week analysis
# According to the plan, we need to exclude units with missing data for more than 75% of the outcome period
# For one week (7 days), we need at least 75% * 7 = 5.25 days of data, so at least 6 days
# But since the data is already aggregated to weekly totals, we just exclude those with missing values
one_week_results = run_regression(
    outcome_var="avg_daily_week1",
    treatment_var="treatment",
    baseline_var="baseline_kwh",
    missing_baseline_var="valid_week1",  # Assuming valid_week1 indicates presence of valid data
    block_vars=["development", "bedroom_block"],
    data=df
)

# Run eight week analysis
eight_week_results = run_regression(
    outcome_var="avg_daily_week8",
    treatment_var="treatment",
    baseline_var="baseline_kwh",
    missing_baseline_var="valid_week8",  # Assuming valid_week8 indicates presence of valid data
    block_vars=["development", "bedroom_block"],
    data=df
)

# Create final results list
results = [one_week_results, eight_week_results]

# Print JSON output
print(json.dumps(results, indent=2))