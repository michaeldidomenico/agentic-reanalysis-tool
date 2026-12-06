import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0009/input/raw_data/hud_energy.xlsx')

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

# Define the model formula components
outcome_vars = ['week1_kwh', 'week8_kwh']
estimands = ['one_week', 'eight_week']

results = []

for outcome_var, estimand in zip(outcome_vars, estimands):
    # Prepare data for modeling
    model_df = df[['treatment', 'baseline_kwh', 'development', 'bedroom_block', outcome_var]].dropna()
    
    # Create block indicators (development x bedroom_block)
    model_df['dev_block'] = model_df['development'].astype(str) + '_' + model_df['bedroom_block'].astype(str)
    
    # Add intercept and treatment indicator
    model_df['intercept'] = 1
    
    # Prepare design matrix
    X = model_df[['intercept', 'treatment', 'baseline_kwh', 'dev_block']]
    
    # Create dummy variables for dev_block
    X = pd.get_dummies(X, columns=['dev_block'], prefix='dev_block')
    
    # Ensure all required columns exist
    for col in ['intercept', 'treatment', 'baseline_kwh']:
        if col not in X.columns:
            X[col] = 0
    
    y = model_df[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X).fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    try:
        beta1 = model.params['treatment']
        se_beta1 = model.bse['treatment']
        p_value = model.pvalues['treatment']
        
        # Calculate 95% CI
        ci_lower = beta1 - 1.96 * se_beta1
        ci_upper = beta1 + 1.96 * se_beta1
        
        # Model summary
        model_summary = f"OLS regression with HC2 standard errors. N={len(model_df)}"
        
        # Decision notes
        decision_notes = [
            "Model uses HC2 robust standard errors",
            "Includes baseline energy use as covariate",
            "Controls for development and bedroom block fixed effects",
            "Treatment effect estimated via intent-to-treat"
        ]
        
        result = {
            "outcome": outcome_var,
            "estimate": float(beta1),
            "standard_error": float(se_beta1),
            "p_value": float(p_value),
            "n_analytic": int(len(model_df)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand,
            "decision_notes": decision_notes
        }
        
        results.append(result)
        
    except KeyError:
        # Handle case where treatment coefficient is not found
        continue

print(json.dumps(results))