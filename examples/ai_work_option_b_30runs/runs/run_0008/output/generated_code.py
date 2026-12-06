import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0008/input/raw_data/hud_energy.xlsx')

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

# Prepare data for analysis
# For one-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])
df_week1['avg_daily_kwh_week1'] = df_week1['week1_kwh'] / 7  # Average daily energy use

# For eight-week analysis
df_week8 = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
df_week8['avg_daily_kwh_week8'] = df_week8['week8_kwh'] / 56  # Average daily energy use

# Create block fixed effects variables
df_week1['dev_block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['dev_block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Define function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare model matrix
    X = df_subset[['treatment', 'baseline_kwh', 'dev_block']]
    
    # Create dummy variables for dev_block
    X_dummies = pd.get_dummies(X, columns=['dev_block'], prefix='dev_block', drop_first=True)
    
    # Add intercept
    X_dummies['intercept'] = 1
    
    y = df_subset[outcome_var]
    
    # Drop rows with missing values in any of the variables
    clean_data = pd.concat([y, X_dummies], axis=1).dropna()
    y_clean = clean_data[outcome_var]
    X_clean = clean_data[X_dummies.columns]
    
    # Run regression
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Calculate 95% CI
    ci_lower = estimate - 1.96 * std_err
    ci_upper = estimate + 1.96 * std_err
    
    # Number of observations
    n_obs = len(clean_data)
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}. Estimand: {estimand_name}"
    
    # Decision notes
    decision_notes = [
        f"Using HC2 robust standard errors",
        f"Sample size: {n_obs} observations",
        f"Estimand: {estimand_name}",
        f"Model includes baseline energy use and development by bedroom block fixed effects"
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

# One-week analysis
result_week1 = run_regression(df_week1, 'avg_daily_kwh_week1', 'Average daily energy use reduction in one week')
results.append(result_week1)

# Eight-week analysis
result_week8 = run_regression(df_week8, 'avg_daily_kwh_week8', 'Average daily energy use reduction in eight weeks')
results.append(result_week8)

# Print results as JSON
print(json.dumps(results, indent=2))