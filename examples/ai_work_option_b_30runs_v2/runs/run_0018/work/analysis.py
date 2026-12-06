import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0018/input/raw_data/hud_energy.xlsx')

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

# Define the outcome periods
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# Create the analysis dataset with proper filtering
# For one week analysis, keep only units with valid week1 data
df_week1 = df[df['week1_kwh'].notna()].copy()
# For eight week analysis, keep only units with valid week8 data  
df_week8 = df[df['week8_kwh'].notna()].copy()

# Create block fixed effects (development by bedroom block)
df_week1['dev_block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['dev_block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Prepare results list
results = []

# Function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Create model matrix
    X = df_subset[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(df_subset['dev_block'], prefix='block')
    X = pd.concat([X, block_dummies], axis=1)
    
    # Remove intercept for block fixed effects
    X = X.drop(columns=['block_1_1'], errors='ignore')  # Drop reference category
    
    # Add constant term for intercept
    X['intercept'] = 1
    
    # Ensure no missing values in model variables
    model_data = pd.concat([df_subset[[outcome_var]], X], axis=1).dropna()
    
    # Extract Y and X
    Y = model_data[outcome_var]
    X_model = model_data[X.columns]
    
    # Run OLS
    model = OLS(Y, X_model)
    results_ols = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef_name = 'treatment'
    if coef_name in results_ols.params.index:
        estimate = results_ols.params[coef_name]
        std_err = results_ols.bse[coef_name]
        p_value = results_ols.pvalues[coef_name]
        
        # Confidence interval (95%)
        ci_lower = results_ols.conf_int().loc[coef_name, 0]
        ci_upper = results_ols.conf_int().loc[coef_name, 1]
        
        # Number of observations
        n_obs = len(model_data)
        
        # Model summary
        model_summary = f"OLS with HC2 standard errors. Dependent variable: {outcome_var}. Treatment effect: {coef_name}"
        
        # Decision notes
        decision_notes = []
        if p_value < 0.05:
            decision_notes.append("Statistically significant at 5% level")
        else:
            decision_notes.append("Not statistically significant at 5% level")
            
        if abs(estimate) > 0.025:
            decision_notes.append("Effect size exceeds 2.5% threshold")
        else:
            decision_notes.append("Effect size below 2.5% threshold")
            
        # Create result object
        result_obj = {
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
        
        return result_obj
    else:
        # If treatment coefficient not found, return None
        return None

# Run one-week analysis
result_week1 = run_regression(df_week1, 'week1_kwh', 'Average daily energy use reduction in one week')
if result_week1:
    results.append(result_week1)

# Run eight-week analysis
result_week8 = run_regression(df_week8, 'week8_kwh', 'Average daily energy use reduction in eight weeks')
if result_week8:
    results.append(result_week8)

# Print results as JSON
print(json.dumps(results))