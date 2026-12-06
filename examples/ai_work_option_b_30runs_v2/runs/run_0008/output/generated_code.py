import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0008/input/raw_data/hud_energy.xlsx')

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

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define function to run regression
def run_regression(df_subset, outcome_var, treatment_var='treatment'):
    # Drop rows with missing values in key variables
    subset = df_subset.dropna(subset=[outcome_var, treatment_var, 'baseline_kwh', 'block'])
    
    # Prepare variables
    y = subset[outcome_var]
    X = subset[[treatment_var, 'baseline_kwh']]
    X['intercept'] = 1
    
    # Add block fixed effects
    blocks = pd.get_dummies(subset['block'], prefix='block')
    X = pd.concat([X, blocks], axis=1)
    
    # Run regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}. Treatment: {treatment_var}"
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(subset)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average ITT effect of receiving energy feedback letter on {outcome_var}",
        "decision_notes": [
            "Used HC2 robust standard errors",
            f"Regression includes block fixed effects for development and bedroom group combinations",
            f"Model includes baseline energy use as covariate"
        ]
    }

# Run primary analyses
results = []

# One week outcome
week1_result = run_regression(df, 'week1_kwh')
results.append(week1_result)

# Eight week outcome
week8_result = run_regression(df, 'week8_kwh')
results.append(week8_result)

# Print results as JSON
print(json.dumps(results, indent=2))