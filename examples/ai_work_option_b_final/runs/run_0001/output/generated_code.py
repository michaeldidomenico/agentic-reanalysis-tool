import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_final/runs/run_0001/input/raw_data/hud_energy.xlsx')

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

# For the primary analysis, we need to compute average daily energy use
# From the plan: "A measure of average daily energy use will be created by dividing aggregate energy use by the number of days in the outcome period"

# For one-week outcome (August 22 - August 28): 7 days
# For eight-week outcome (August 22 - October 16): 56 days

# Create average daily energy use variables
df['avg_daily_week1'] = df['week1_kwh'] / 7.0
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare for modeling
# Drop rows with missing outcome variables
df_clean_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
df_clean_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])

# Create model formula components
# Y = β₀ + β₁*Treatment + β₂*Baseline + α_block + ε
# Where α_block represents block fixed effects

# Function to run regression and return results
def run_regression(df_subset, outcome_var, outcome_name):
    # Create dummy variables for blocks
    blocks = pd.get_dummies(df_subset['block'], prefix='block')
    
    # Prepare X matrix
    X = pd.concat([df_subset[['treatment', 'baseline_kwh']], blocks], axis=1)
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Prepare y vector
    y = df_subset[outcome_var]
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    coef_name = 'treatment'
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Calculate 95% CI
    ci_lower = estimate - 1.96 * std_err
    ci_upper = estimate + 1.96 * std_err
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors, {len(df_subset)} observations"
    
    # Decision notes
    decision_notes = [
        "Using HC2 robust standard errors as specified",
        "Model includes treatment indicator, baseline energy use, and block fixed effects",
        "Missing outcomes dropped from analysis"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(df_subset)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average ITT effect on {outcome_name}",
        "decision_notes": decision_notes
    }

# Import statsmodels for OLS
import statsmodels.api as sm

# Run regressions
result_week1 = run_regression(df_clean_week1, 'avg_daily_week1', 'average daily energy use (week)')
result_week8 = run_regression(df_clean_week8, 'avg_daily_week8', 'average daily energy use (eight week)')

# Output results as JSON array
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))