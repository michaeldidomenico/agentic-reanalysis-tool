import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b/runs/run_0001/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(bedrooms):
    if bedrooms in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif bedrooms == 3:  # 2 bedroom
        return 2
    elif bedrooms == 4:  # 3 bedroom
        return 3
    else:  # 4 bedroom, 5 bedroom
        return 4

df['bedroom_block'] = df['bedrooms'].apply(create_bedroom_blocks)

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the two primary outcomes
outcomes = {
    'week1_kwh': {
        'name': 'one_week',
        'description': 'Average daily energy use for one week after expected receipt of the first letter'
    },
    'week8_kwh': {
        'name': 'eight_week', 
        'description': 'Average daily energy use for eight weeks after expected receipt of the first letter'
    }
}

results = []

# Process each outcome
for outcome_col, outcome_info in outcomes.items():
    
    # Filter data: exclude missing outcome data
    df_filtered = df.dropna(subset=[outcome_col])
    
    # Exclude units with missing baseline data
    df_filtered = df_filtered.dropna(subset=['baseline_kwh'])
    
    # Create the model formula components
    y = df_filtered[outcome_col]
    treatment = df_filtered['treatment']
    baseline = df_filtered['baseline_kwh']
    
    # Create dummy variables for block fixed effects
    blocks = pd.get_dummies(df_filtered['block'], prefix='block')
    
    # Combine all covariates
    X = pd.concat([treatment, baseline, blocks], axis=1)
    
    # Remove intercept from model matrix to avoid perfect multicollinearity
    # We'll manually add intercept in the model
    
    # Fit the model using OLS
    model = OLS(y, X)
    results_ols = model.fit(cov_type='HC2')  # HC2 robust standard errors
    
    # Extract coefficient of interest (treatment effect)
    coef_name = 'treatment'
    if coef_name in results_ols.params.index:
        estimate = results_ols.params[coef_name]
        std_err = results_ols.bse[coef_name]
        p_value = results_ols.pvalues[coef_name]
        
        # Calculate 95% CI
        ci_lower = estimate - 1.96 * std_err
        ci_upper = estimate + 1.96 * std_err
        
        # Number of observations
        n_obs = len(y)
        
        # Model summary
        model_summary = f"OLS regression with HC2 robust standard errors. Outcome: {outcome_col}. Treatment: treatment."
        
        # Estimand
        estimand = f"Average Intent-to-Treat (ITT) effect of receiving energy feedback letter(s) on {outcome_info['description']}"
        
        # Decision notes
        decision_notes = [
            "Model includes treatment indicator, baseline energy use, and block fixed effects",
            "Robust standard errors (HC2) used for inference",
            "Missing outcome data excluded from analysis",
            "Baseline energy use included as covariate to enhance precision"
        ]
        
        result_obj = {
            "outcome": outcome_col,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_obs),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand,
            "decision_notes": decision_notes
        }
        
        results.append(result_obj)

print(json.dumps(results))