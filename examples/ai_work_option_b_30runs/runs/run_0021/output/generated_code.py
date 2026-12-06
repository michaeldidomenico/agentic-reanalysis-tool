import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0021/input/raw_data/hud_energy.xlsx')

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

# Define the primary analysis models
def run_analysis(outcome_var, outcome_name, weeks_considered):
    # Filter data based on valid weeks for the specific outcome
    if weeks_considered == 'week1':
        valid_mask = df['valid_week1'] == 1
    else:  # week8
        valid_mask = df['valid_week8'] == 1
    
    # Keep only valid observations
    subset_df = df[valid_mask].copy()
    
    # Drop rows with missing outcome values
    subset_df = subset_df.dropna(subset=[outcome_var])
    
    # Prepare variables for regression
    y = subset_df[outcome_var]
    treatment = subset_df['treatment']
    baseline = subset_df['baseline_kwh']
    bedroom_block = subset_df['bedroom_block']
    development = subset_df['development']
    
    # Create block indicators (development x bedroom_block)
    block_vars = pd.get_dummies(development.astype(str) + '_' + bedroom_block.astype(str), drop_first=True)
    
    # Combine all covariates
    X = pd.concat([treatment, baseline, block_vars], axis=1)
    
    # Remove any remaining NaNs
    X = X.dropna()
    y = y.loc[X.index]
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment effect)
    coef_name = 'treatment'
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        
        # Calculate 95% CI
        ci_lower = estimate - 1.96 * std_err
        ci_upper = estimate + 1.96 * std_err
        
        # Model summary
        model_summary = f"OLS with HC2 standard errors. Dependent variable: {outcome_name}"
        
        # Decision notes
        decision_notes = [
            f"Analytic sample size: {len(y)}",
            f"Outcome variable: {outcome_name}",
            "Model includes treatment indicator, baseline energy use, and block fixed effects"
        ]
        
        # Return result object
        result = {
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(len(y)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": f"Average ITT effect on {outcome_name}",
            "decision_notes": decision_notes
        }
        
        return result
    else:
        # If treatment coefficient not found, return None
        return None

# Run both analyses
results = []

# Week 1 analysis
week1_result = run_analysis('week1_kwh', 'average daily energy use (week 1)', 'week1')
if week1_result:
    results.append(week1_result)

# Week 8 analysis  
week8_result = run_analysis('week8_kwh', 'average daily energy use (week 8)', 'week8')
if week8_result:
    results.append(week8_result)

# Output results as JSON
print(json.dumps(results))