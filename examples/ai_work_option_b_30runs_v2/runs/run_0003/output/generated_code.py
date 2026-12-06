import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0003/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
# Block 1: efficiency, studio, 1 bedroom
# Block 2: 2 bedroom  
# Block 3: 3 bedroom
# Block 4: 4, 5 bedroom
df['bedroom_block'] = df['bedrooms'].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4})

# Create block fixed effects (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For the primary analysis, we need to handle missing data appropriately
# According to the plan, we'll exclude units with missing data for more than 75% of the outcome period
# For week1: 100% of 15-min intervals in a week = 672 intervals
# For week8: 100% of 15-min intervals in 8 weeks = 5376 intervals
# But since we're using the aggregated daily kWh values, we'll check for missing week1_kwh and week8_kwh

# Define the primary outcomes
primary_outcomes = {
    'week1_kwh': 'one_week',
    'week8_kwh': 'eight_week'
}

# Prepare results list
results = []

# Process each outcome
for outcome_col, estimand in primary_outcomes.items():
    # Create a subset of data with complete cases for the outcome variable
    subset = df.dropna(subset=[outcome_col, 'treatment', 'baseline_kwh', 'block'])
    
    # Create the model matrix
    X = subset[['treatment', 'baseline_kwh']]
    X = pd.get_dummies(X, columns=['treatment'], prefix='treatment')
    X = X.rename(columns={'treatment_1': 'treatment'})
    
    # Add intercept
    X['intercept'] = 1
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(subset['block'], prefix='block')
    X = pd.concat([X, block_dummies], axis=1)
    
    # Remove the first block dummy to avoid perfect multicollinearity with intercept
    X = X.drop(columns=[X.columns[1]])  # Drop first block dummy
    
    y = subset[outcome_col]
    
    # Fit OLS model
    model = OLS(y, X)
    results_ols = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    estimate = results_ols.params[coef_name]
    std_err = results_ols.bse[coef_name]
    p_value = results_ols.pvalues[coef_name]
    
    # Calculate 95% confidence interval
    ci_lower = estimate - 1.96 * std_err
    ci_upper = estimate + 1.96 * std_err
    
    # Number of observations in analytic sample
    n_analytic = len(subset)
    
    # Create model summary string
    model_summary = f"OLS regression with HC2 standard errors, {len(subset)} observations"
    
    # Decision notes
    decision_notes = [
        f"Using {outcome_col} as outcome variable",
        f"Estimand: {estimand}",
        "Model includes treatment indicator, baseline kWh, and block fixed effects",
        "Missing data handled by excluding observations with missing values in model variables"
    ]
    
    # Append result
    results.append({
        "outcome": outcome_col,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": decision_notes
    })

# Print JSON output
print(json.dumps(results, indent=2))