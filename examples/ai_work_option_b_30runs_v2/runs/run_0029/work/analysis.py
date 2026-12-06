import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0029/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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

# Calculate average daily energy use for one week and eight week periods
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For one week outcome
df['avg_daily_week1'] = df['week1_kwh'] / 7.0

# For eight week outcome
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Create block fixed effects (development by bedroom size group)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the estimands and their corresponding models
estimands = [
    {
        "name": "one_week_effect",
        "outcome": "avg_daily_week1",
        "description": "Average daily energy use reduction in the week after receiving the first feedback letter"
    },
    {
        "name": "eight_week_effect", 
        "outcome": "avg_daily_week8",
        "description": "Average daily energy use reduction over the eight week period with four feedback letters"
    }
]

results = []

for estimand in estimands:
    outcome_var = estimand["outcome"]
    
    # Prepare data for modeling
    model_data = df[['treatment', 'baseline_kwh', 'valid_week1', 'valid_week8', 'block', outcome_var]].copy()
    
    # Remove rows with missing outcome values
    model_data = model_data.dropna(subset=[outcome_var])
    
    # For one week, also remove rows where valid_week1 is 0 (missing data)
    if estimand["name"] == "one_week_effect":
        model_data = model_data[model_data['valid_week1'] == 1]
        
    # For eight week, also remove rows where valid_week8 is 0 (missing data)
    if estimand["name"] == "eight_week_effect":
        model_data = model_data[model_data['valid_week8'] == 1]
    
    # Create dummy variables for block fixed effects
    block_dummies = pd.get_dummies(model_data['block'], prefix='block')
    
    # Combine with other variables
    X = pd.concat([
        model_data[['treatment', 'baseline_kwh']], 
        block_dummies
    ], axis=1)
    
    y = model_data[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X).fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = model.params['treatment']
    treatment_se = model.bse['treatment']
    treatment_pval = model.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = model.conf_int().loc['treatment', 0]
    ci_upper = model.conf_int().loc['treatment', 1]
    
    # Number of observations
    n_obs = len(model.resid)
    
    # Model summary
    model_summary = str(model.summary())
    
    # Decision notes
    decision_notes = [
        f"Model includes treatment indicator, baseline energy use, and block fixed effects.",
        f"Sample size: {n_obs} observations."
    ]
    
    # Add result
    result = {
        "outcome": outcome_var,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand["name"],
        "decision_notes": decision_notes
    }
    
    results.append(result)

print(json.dumps(results))