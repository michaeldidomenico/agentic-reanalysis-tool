import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0022/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom or higher
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Function to run regression
def run_regression(df, outcome_var, estimand_name):
    # Prepare data
    df_reg = df[['treatment', 'baseline_kwh', 'bedroom_block', 'development']].copy()
    df_reg['intercept'] = 1
    
    # Add block fixed effects
    df_reg = pd.get_dummies(df_reg, columns=['bedroom_block', 'development'], prefix=['block_bedroom', 'block_dev'])
    
    # Filter for complete cases
    mask = df_reg[['treatment', 'baseline_kwh']].notna().all(axis=1)
    df_reg = df_reg.loc[mask]
    
    # Create dependent variable
    if outcome_var == 'week1_kwh':
        df_reg['y'] = df_reg['week1_kwh'] / 7
    elif outcome_var == 'week8_kwh':
        df_reg['y'] = df_reg['week8_kwh'] / 56
    
    # Run regression
    y = df_reg['y']
    X = df_reg[['intercept', 'treatment', 'baseline_kwh'] + [col for col in df_reg.columns if col.startswith('block_bedroom') or col.startswith('block_dev')]]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract results
    estimate = results.params['treatment']
    std_err = results.bse['treatment']
    p_value = results.pvalues['treatment']
    conf_int = results.conf_int(alpha=0.05).loc['treatment']
    
    # Count observations
    n_obs = len(df_reg)
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}"
    
    # Decision notes
    decision_notes = [
        "Using HC2 robust standard errors as specified",
        "Model includes block fixed effects (development and bedroom blocks)",
        "Baseline energy use included as covariate"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Process week1 outcome
df_week1 = df[df['week1_kwh'].notna()].copy()
result_week1 = run_regression(df_week1, 'week1_kwh', 'Average daily energy use reduction in one week')

# Process week8 outcome  
df_week8 = df[df['week8_kwh'].notna()].copy()
result_week8 = run_regression(df_week8, 'week8_kwh', 'Average daily energy use reduction in eight weeks')

# Output results as JSON array
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))