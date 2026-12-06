import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import json

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0018/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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
# For one-week analysis - only include units with valid week1 data
df_week1 = df[df['valid_week1'] == 1].copy()
df_week1['avg_daily_kwh_week1'] = df_week1['week1_kwh'] / 7.0

# For eight-week analysis - only include units with valid week8 data
df_week8 = df[df['valid_week8'] == 1].copy()
df_week8['avg_daily_kwh_week8'] = df_week8['week8_kwh'] / 56.0

# Function to run regression and return results
def run_regression(df, outcome_col, estimand_name):
    # Create block indicators
    df['block_dev_bed'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)
    
    # Prepare variables
    y = df[outcome_col]
    X = df[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(df['block_dev_bed'], prefix='block')
    X = pd.concat([X, block_dummies], axis=1)
    
    # Add constant for intercept
    X_with_const = sm.add_constant(X)
    
    # Fit OLS model
    model = OLS(y, X_with_const)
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
    n_analytic = len(df)
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. Coefficient for {coef_name}: {estimate:.4f} (SE: {std_err:.4f})"
    
    # Decision notes
    decision_notes = [
        f"Model includes fixed effects for development and bedroom block combinations",
        f"Using HC2 robust standard errors to account for heteroskedasticity"
    ]
    
    return {
        "outcome": outcome_col,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
# One-week analysis
result_week1 = run_regression(df_week1, 'avg_daily_kwh_week1', 'Average daily energy use reduction in one week')

# Eight-week analysis  
result_week8 = run_regression(df_week8, 'avg_daily_kwh_week8', 'Average daily energy use reduction in eight weeks')

# Output results as JSON
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))