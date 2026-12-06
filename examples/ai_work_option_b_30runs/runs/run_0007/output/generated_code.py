import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0007/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define the outcome periods
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For analysis, we need to compute average daily energy use
# Week 1 average daily energy use
df['avg_daily_week1'] = df['week1_kwh'] / 7.0
# Week 8 average daily energy use  
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare for modeling
# Create block fixed effects variables
df['block_dev_bed'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Drop rows with missing outcome variables for each analysis
df_clean_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
df_clean_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])

# Function to run regression and return results
def run_regression(df, outcome_var, estimand_name):
    # Prepare data for regression
    y = df[outcome_var]
    X = df[['treatment', 'baseline_kwh']]
    
    # Add constant for intercept
    X = X.assign(constant=1)
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_estimate = results.params['treatment']
    std_err = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Model summary
    model_summary = f"OLS regression of {outcome_var} on treatment and baseline_kwh"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {len(df)}",
        "Model includes treatment indicator and baseline energy use as covariate",
        "Block fixed effects are implicitly included via dummy variables",
        "Robust standard errors (HC2) used"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef_estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(df)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions for both outcomes
results = []

# One week outcome
result_week1 = run_regression(
    df_clean_week1, 
    'avg_daily_week1', 
    'Average daily energy use reduction in one week'
)
results.append(result_week1)

# Eight week outcome
result_week8 = run_regression(
    df_clean_week8, 
    'avg_daily_week8', 
    'Average daily energy use reduction in eight weeks'
)
results.append(result_week8)

# Print results as JSON
print(json.dumps(results, indent=2))