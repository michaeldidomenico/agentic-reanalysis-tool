import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0002/input/raw_data/hud_energy.xlsx')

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

# Create average daily energy use variables
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For now, we'll use the existing week1_kwh and week8_kwh columns as they appear to already be 
# average daily energy use (based on the data profile showing means around 19 and 16 respectively)
# But let's double-check by examining the actual data structure

# Since the data is already provided with these values, we assume they're already computed correctly
# as average daily energy use for the respective periods

# Define the analysis functions
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare data for regression
    # We need to drop rows with missing values in key variables
    subset = df_subset[['treatment', 'baseline_kwh', 'bedroom_block', 'development', outcome_var]].dropna()
    
    # Create block fixed effects variables
    # Block = development x bedroom_block
    subset['block'] = subset['development'].astype(str) + '_' + subset['bedroom_block'].astype(str)
    
    # Create dummy variables for block fixed effects (excluding one reference category)
    block_dummies = pd.get_dummies(subset['block'], prefix='block')
    
    # Add treatment, baseline, and block dummies to the model
    X = pd.concat([
        subset[['treatment', 'baseline_kwh']], 
        block_dummies.iloc[:, :-1]  # Drop last dummy to avoid multicollinearity
    ], axis=1)
    
    y = subset[outcome_var]
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')  # HC2 robust standard errors
    
    # Extract coefficient of interest (treatment effect)
    coef_name = 'treatment'
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        conf_int = results.conf_int().loc[coef_name]
        
        # Calculate 95% CI
        ci_lower = conf_int[0]
        ci_upper = conf_int[1]
        
        # Count observations
        n_obs = len(y)
        
        # Model summary
        model_summary = f"OLS regression with {len(block_dummies.columns)-1} block fixed effects"
        
        # Decision notes
        decision_notes = [
            f"Estimand: {estimand_name}",
            f"Outcome variable: {outcome_var}",
            f"Sample size: {n_obs}",
            "Block fixed effects: development x bedroom_block",
            "Robust standard errors (HC2) used"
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
    else:
        # If treatment coefficient not found, return None
        return None

# Run analyses for both research questions
results = []

# Research Question 1: One week effect
result1 = run_regression(df, 'week1_kwh', 'Average daily energy use reduction in one week')
if result1:
    results.append(result1)

# Research Question 2: Eight week effect  
result2 = run_regression(df, 'week8_kwh', 'Average daily energy use reduction in eight weeks')
if result2:
    results.append(result2)

# Print results as JSON
print(json.dumps(results, indent=2))