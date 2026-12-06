import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0006/input/raw_data/hud_energy.xlsx')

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
    # Prepare data for analysis
    # Exclude units with missing outcome data
    subset_df = df.dropna(subset=[outcome_var, 'treatment', 'baseline_kwh'])
    
    # Create block fixed effects (development x bedroom_block)
    subset_df['block'] = subset_df['development'].astype(str) + '_' + subset_df['bedroom_block'].astype(str)
    
    # Create model matrix
    X = pd.DataFrame({
        'treatment': subset_df['treatment'],
        'baseline_kwh': subset_df['baseline_kwh']
    })
    
    # Add block fixed effects
    blocks = pd.get_dummies(subset_df['block'], prefix='block')
    X = pd.concat([X, blocks], axis=1)
    
    y = subset_df[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X)
    results_ols = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = results_ols.params['treatment']
    treatment_se = results_ols.bse['treatment']
    treatment_pvalue = results_ols.pvalues['treatment']
    
    # Calculate 95% confidence interval
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. N={len(y)}"
    
    # Decision notes
    decision_notes = [
        f"Model includes treatment indicator, baseline energy use, and block fixed effects",
        f"Block fixed effects: {len(blocks.columns)} dummy variables"
    ]
    
    # Create result object
    result = {
        "outcome": outcome_var,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pvalue),
        "n_analytic": int(len(y)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": decision_notes
    }
    
    results.append(result)

print(json.dumps(results))