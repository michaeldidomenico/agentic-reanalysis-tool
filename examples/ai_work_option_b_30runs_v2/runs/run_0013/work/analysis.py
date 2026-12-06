import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0013/input/raw_data/hud_energy.xlsx')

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

# Define block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to run regression analysis
def run_regression(df_subset, outcome_var, treatment_var='treatment'):
    # Drop rows with missing values in key variables
    subset = df_subset.dropna(subset=[outcome_var, treatment_var, 'baseline_kwh', 'block'])
    
    # Create formula components
    y = subset[outcome_var]
    X = subset[[treatment_var, 'baseline_kwh']]
    X['intercept'] = 1
    
    # Add block fixed effects manually (using dummy variables)
    blocks = pd.get_dummies(subset['block'], prefix='block')
    X = pd.concat([X, blocks], axis=1)
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        
        # Calculate 95% confidence interval
        ci_lower = estimate - 1.96 * std_err
        ci_upper = estimate + 1.96 * std_err
        
        # Model summary
        model_summary = f"OLS with HC2 standard errors, N={len(subset)}"
        
        return {
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(len(subset)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": "Average Intent-to-Treat Effect",
            "decision_notes": [
                "Used HC2 robust standard errors as specified",
                "Included block fixed effects (development x bedroom group)",
                "Included baseline energy use as covariate"
            ]
        }
    else:
        return None

# Process one-week outcome
week1_results = run_regression(df, 'week1_kwh')

# Process eight-week outcome
week8_results = run_regression(df, 'week8_kwh')

# Output results as JSON array
results = [week1_results, week8_results]
print(json.dumps(results, indent=2))