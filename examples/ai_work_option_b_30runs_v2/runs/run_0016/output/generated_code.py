import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0016/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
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

# Define block fixed effects (development by bedroom size group)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(y_var, x_vars, data):
    # Prepare data
    subset = data[[y_var] + x_vars + ['block']].dropna()
    
    # Create dummy variables for blocks
    blocks_dummies = pd.get_dummies(subset['block'], prefix='block')
    
    # Combine with original variables
    X = pd.concat([subset[x_vars], blocks_dummies], axis=1)
    y = subset[y_var]
    
    # Run regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        ci_lower = results.conf_int()[0][coef_name]
        ci_upper = results.conf_int()[1][coef_name]
    else:
        estimate = np.nan
        std_err = np.nan
        p_value = np.nan
        ci_lower = np.nan
        ci_upper = np.nan
    
    # Create model summary
    model_summary = f"OLS regression with HC2 standard errors. N={len(subset)}"
    
    return {
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(subset)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary
    }

# Run primary analyses
results = []

# Primary analysis 1: One week outcome
week1_results = run_regression(
    'week1_kwh',
    ['treatment', 'baseline_kwh'],
    df
)

# Add estimand information
week1_results["outcome"] = "week1_kwh"
week1_results["estimand"] = "Average intent-to-treat effect of receiving energy feedback letter on average daily energy use in the week after receiving the letter"
week1_results["decision_notes"] = [
    "Used week1_kwh as outcome variable",
    "Included treatment indicator and baseline energy use as covariates",
    "Added block fixed effects (development by bedroom size group)",
    "Used HC2 robust standard errors",
    "Sample excludes units with missing values in any model variables"
]

results.append(week1_results)

# Primary analysis 2: Eight week outcome
week8_results = run_regression(
    'week8_kwh',
    ['treatment', 'baseline_kwh'],
    df
)

# Add estimand information
week8_results["outcome"] = "week8_kwh"
week8_results["estimand"] = "Average intent-to-treat effect of receiving four energy feedback letters on average daily energy use over eight weeks"
week8_results["decision_notes"] = [
    "Used week8_kwh as outcome variable",
    "Included treatment indicator and baseline energy use as covariates",
    "Added block fixed effects (development by bedroom size group)",
    "Used HC2 robust standard errors",
    "Sample excludes units with missing values in any model variables"
]

results.append(week8_results)

print(json.dumps(results))