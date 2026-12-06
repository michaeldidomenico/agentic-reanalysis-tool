import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0025/input/raw_data/hud_energy.xlsx')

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
    # Prepare data
    vars_to_include = [treatment_var, 'baseline_kwh', 'block']
    
    # Remove rows with missing values in any of the variables
    subset = df_subset[vars_to_include + [outcome_var]].dropna()
    
    # Convert block to dummy variables
    dummies = pd.get_dummies(subset['block'], prefix='block')
    
    # Combine data
    X = pd.concat([subset[[treatment_var, 'baseline_kwh']], dummies], axis=1)
    y = subset[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X).fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = model.params[coef_name]
    std_err = model.bse[coef_name]
    p_value = model.pvalues[coef_name]
    
    # Calculate 95% confidence interval
    ci_lower = model.conf_int().loc[coef_name, 0]
    ci_upper = model.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = f"OLS with HC2 standard errors. N={len(y)}"
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(y)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": [
            f"Using {outcome_var} as outcome variable",
            "Model includes treatment indicator, baseline energy use, and block fixed effects"
        ]
    }

# Run regressions for both outcomes
results = []

# One week outcome
week1_result = run_regression(df, 'week1_kwh')
week1_result["estimand"] = "Average Intent-to-Treat Effect on One Week Energy Use"
results.append(week1_result)

# Eight week outcome
week8_result = run_regression(df, 'week8_kwh')
week8_result["estimand"] = "Average Intent-to-Treat Effect on Eight Week Energy Use"
results.append(week8_result)

print(json.dumps(results))