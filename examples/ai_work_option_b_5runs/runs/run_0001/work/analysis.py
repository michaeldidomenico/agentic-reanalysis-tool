import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs/runs/run_0001/input/raw_data/hud_energy.xlsx')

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

# Define function to compute regression results
def run_regression(df_subset, outcome_var, treatment_var='treatment', covariates=None):
    # Prepare data
    model_data = df_subset[[outcome_var, treatment_var] + (covariates or [])].dropna()
    
    # Add intercept
    model_data['intercept'] = 1
    
    # Prepare matrices
    X = model_data[['intercept', treatment_var] + (covariates or [])]
    y = model_data[outcome_var]
    
    # Fit OLS
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract results
    coef = results.params[treatment_var]
    se = results.bse[treatment_var]
    pval = results.pvalues[treatment_var]
    ci_lower = results.conf_int().loc[treatment_var, 0]
    ci_upper = results.conf_int().loc[treatment_var, 1]
    
    # Count observations
    n_obs = len(model_data)
    
    # Model summary
    model_summary = f"OLS with HC2 standard errors. N={n_obs}"
    
    return {
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary
    }

# Run primary analyses
results = []

# Primary analysis 1: One week outcome
outcome_var_week1 = 'week1_kwh'
# Filter data for valid week1 data
df_week1 = df[df['valid_week1'] == 1].copy()

# Create block fixed effects (development x bedroom_block)
df_week1['block_fe'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)

# Run regression for one week
reg_results_week1 = run_regression(
    df_week1,
    outcome_var_week1,
    covariates=['baseline_kwh', 'block_fe']
)

# Add required fields
reg_results_week1["outcome"] = outcome_var_week1
reg_results_week1["estimand"] = "Average intent-to-treat effect of receiving energy feedback letter on average daily energy use in the week after receiving the first letter"
reg_results_week1["decision_notes"] = [
    "Used one-week outcome period (August 22 - August 28)",
    "Included baseline energy use as covariate",
    "Included block fixed effects (development x bedroom size group)",
    "Used HC2 robust standard errors",
    "Excluded units with missing data for week1"
]

results.append(reg_results_week1)

# Primary analysis 2: Eight week outcome
outcome_var_week8 = 'week8_kwh'
# Filter data for valid week8 data
df_week8 = df[df['valid_week8'] == 1].copy()

# Create block fixed effects (development x bedroom_block)
df_week8['block_fe'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Run regression for eight week
reg_results_week8 = run_regression(
    df_week8,
    outcome_var_week8,
    covariates=['baseline_kwh', 'block_fe']
)

# Add required fields
reg_results_week8["outcome"] = outcome_var_week8
reg_results_week8["estimand"] = "Average intent-to-treat effect of receiving energy feedback letters on average daily energy use during the eight week period"
reg_results_week8["decision_notes"] = [
    "Used eight-week outcome period (August 22 - October 16)",
    "Included baseline energy use as covariate",
    "Included block fixed effects (development x bedroom size group)",
    "Used HC2 robust standard errors",
    "Excluded units with missing data for week8"
]

results.append(reg_results_week8)

print(json.dumps(results))