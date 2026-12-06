import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs_v2/runs/run_0003/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define the outcome periods as described in the plan
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# Prepare for modeling
# For one-week analysis, exclude units with missing week1_kwh data
df_week1 = df.dropna(subset=['week1_kwh'])

# For eight-week analysis, exclude units with missing week8_kwh data
df_week8 = df.dropna(subset=['week8_kwh'])

# Create block fixed effects (development x bedroom_block)
df_week1['block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(df_subset, outcome_col, description):
    # Prepare variables for regression
    y = df_subset[outcome_col]
    X = df_subset[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    blocks = pd.get_dummies(df_subset['block'], drop_first=True)
    X = pd.concat([X, blocks], axis=1)
    
    # Drop rows with missing values in any of the variables
    reg_data = pd.concat([y, X], axis=1).dropna()
    
    y_reg = reg_data[y.name]
    X_reg = reg_data.drop(columns=[y.name])
    
    # Fit OLS model
    model = OLS(y_reg, X_reg)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef_name = 'treatment'
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        conf_int = results.conf_int().loc[coef_name]
        
        # Calculate 95% CI
        ci_lower = conf_int[0]
        ci_upper = conf_int[1]
        
        # Number of observations
        n_obs = len(reg_data)
        
        # Model summary
        model_summary = f"OLS regression with HC2 standard errors. {description}"
        
        # Decision notes
        decision_notes = [
            f"Model includes treatment indicator and baseline energy use as covariates",
            f"Block fixed effects included for development and bedroom size combinations"
        ]
        
        return {
            "outcome": outcome_col,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_obs),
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
result_week1 = run_regression(df_week1, 'week1_kwh', 'One-week outcome period')
if result_week1:
    results.append(result_week1)

# Eight-week analysis
result_week8 = run_regression(df_week8, 'week8_kwh', 'Eight-week outcome period')
if result_week8:
    results.append(result_week8)

# Print results as JSON
print(json.dumps(results))