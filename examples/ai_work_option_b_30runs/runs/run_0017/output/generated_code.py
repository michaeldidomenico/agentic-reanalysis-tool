import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0017/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Prepare data for analysis
# For one-week outcome - only include units with valid week1 data
df_week1 = df[df['valid_week1'] == 1].copy()
df_week1['avg_daily_kwh_week1'] = df_week1['week1_kwh'] / 7  # Average daily energy use

# For eight-week outcome - only include units with valid week8 data
df_week8 = df[df['valid_week8'] == 1].copy()
df_week8['avg_daily_kwh_week8'] = df_week8['week8_kwh'] / 56  # Average daily energy use

# Create block fixed effects variables
df_week1['development_block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['development_block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(df_subset, y_col, outcome_name):
    # Define model variables
    X = df_subset[['treatment', 'baseline_kwh']]
    X['intercept'] = 1
    
    # Add block fixed effects
    blocks = pd.get_dummies(df_subset['development_block'], prefix='block')
    X = pd.concat([X, blocks], axis=1)
    
    y = df_subset[y_col]
    
    # Drop any remaining NaNs
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y_col]
    X_clean = clean_data[X.columns]
    
    # Run OLS
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    coef_name = 'treatment'
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        
        # Calculate 95% CI
        ci_lower = estimate - 1.96 * std_err
        ci_upper = estimate + 1.96 * std_err
        
        # Model summary
        model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {y_col}"
        
        # Number of observations
        n_analytic = len(y_clean)
        
        # Decision notes
        decision_notes = [
            f"Analysis conducted for {outcome_name} outcome",
            f"Sample size: {n_analytic}",
            "Block fixed effects included (development x bedroom group)"
        ]
        
        return {
            "outcome": y_col,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_analytic),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": "Average Intent-to-Treat Effect",
            "decision_notes": decision_notes
        }
    else:
        return None

# Run regressions
results = []

# One-week analysis
result_week1 = run_regression(df_week1, 'avg_daily_kwh_week1', 'one-week')
if result_week1:
    results.append(result_week1)

# Eight-week analysis
result_week8 = run_regression(df_week8, 'avg_daily_kwh_week8', 'eight-week')
if result_week8:
    results.append(result_week8)

# Output results as JSON
print(json.dumps(results, indent=2))