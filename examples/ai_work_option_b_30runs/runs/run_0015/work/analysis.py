import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0015/input/raw_data/hud_energy.xlsx')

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

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the two primary outcomes
outcomes = {
    'week1_kwh': 'one_week',
    'week8_kwh': 'eight_week'
}

# Prepare results list
results = []

# Process each outcome
for outcome_var, outcome_name in outcomes.items():
    # Create subset with complete cases for the outcome variable
    subset = df.dropna(subset=[outcome_var, 'treatment', 'baseline_kwh'])
    
    # Create the model formula components
    y = subset[outcome_var]
    treatment = subset['treatment']
    baseline = subset['baseline_kwh']
    
    # Create dummy variables for blocks (excluding first to avoid multicollinearity)
    block_dummies = pd.get_dummies(subset['block'], prefix='block', drop_first=True)
    
    # Combine all regressors
    X = pd.concat([treatment, baseline, block_dummies], axis=1)
    
    # Fit the model
    model = OLS(y, X)
    results_model = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = results_model.params['treatment']
    treatment_se = results_model.bse['treatment']
    treatment_pvalue = results_model.pvalues['treatment']
    
    # Calculate 95% confidence interval
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {len(subset)} units",
        "Model includes treatment indicator, baseline energy use, and block fixed effects",
        "Block fixed effects created from development x bedroom block combinations"
    ]
    
    # Add to results
    results.append({
        "outcome": outcome_var,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pvalue),
        "n_analytic": int(len(subset)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average ITT effect on {outcome_name} energy use",
        "decision_notes": decision_notes
    })

print(json.dumps(results))