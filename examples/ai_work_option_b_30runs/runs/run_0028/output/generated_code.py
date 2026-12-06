import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
file_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0028/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(file_path)

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    bedrooms = row['bedrooms']
    if bedrooms in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif bedrooms == 3:  # 2 bedroom
        return 2
    elif bedrooms == 4:  # 3 bedroom
        return 3
    elif bedrooms >= 5:  # 4 or 5 bedroom
        return 4
    else:
        return None

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define block variable for fixed effects (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Calculate average daily energy use for one week and eight week periods
# Based on the plan, we need to calculate average daily energy use
# The week1_kwh and week8_kwh are already total energy use for the period
# So we divide by number of days (7 for week, 56 for 8 weeks)
df['avg_daily_week1'] = df['week1_kwh'] / 7.0
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare data for modeling
# Remove any rows with missing outcome variables
df_clean_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
df_clean_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])

# Define the regression model function
def run_regression(df, outcome_var, estimand_name):
    # Create fixed effects variables
    dummies = pd.get_dummies(df['block'], prefix='block')
    
    # Combine all variables for regression
    X = pd.concat([
        df[['treatment', 'baseline_kwh']], 
        dummies
    ], axis=1)
    
    # Drop any rows with missing values in regression variables
    clean_data = pd.concat([df[[outcome_var, 'treatment', 'baseline_kwh', 'block']], dummies], axis=1).dropna()
    
    y = clean_data[outcome_var]
    X = clean_data[['treatment', 'baseline_kwh'] + [col for col in dummies.columns]]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Number of observations
    n_obs = len(clean_data)
    
    # Model summary
    model_summary = f"OLS regression with {len(dummies.columns)} block fixed effects"
    
    # Decision notes
    decision_notes = [
        "Using heteroskedasticity-robust (HC2) standard errors",
        f"Estimand: {estimand_name}",
        "Model includes treatment indicator and baseline energy use as covariates",
        "Block fixed effects included for development and bedroom size combinations"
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
result_week1 = run_regression(df_clean_week1, 'avg_daily_week1', 'Average daily energy use reduction in the week after receiving the first feedback letter')
result_week8 = run_regression(df_clean_week8, 'avg_daily_week8', 'Average daily energy use reduction over the eight-week period with four feedback letters')

# Output results as JSON
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))