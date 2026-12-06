import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs_v2/runs/run_0004/input/raw_data/hud_energy.xlsx')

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

# Define the outcome periods
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For the analysis, we need to compute average daily energy use
# Average daily energy use = total energy use / number of days in period

# Create block fixed effects (development x bedroom_block)
df['dev_bedroom'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(outcome_var, outcome_name, estimand):
    # Prepare data
    model_data = df[['treatment', 'baseline_kwh', 'valid_week1', 'valid_week8', 'dev_bedroom']].copy()
    
    # Add outcome variable
    model_data[outcome_var] = df[outcome_var]
    
    # Drop rows with missing outcome or treatment
    model_data = model_data.dropna(subset=[outcome_var, 'treatment', 'baseline_kwh'])
    
    # For week1, also exclude units with valid_week1 = 0
    if outcome_name == "week1":
        model_data = model_data[model_data['valid_week1'] == 1]
    
    # For week8, also exclude units with valid_week8 = 0
    if outcome_name == "week8":
        model_data = model_data[model_data['valid_week8'] == 1]
    
    # Create dummy variables for fixed effects
    fe_dummies = pd.get_dummies(model_data['dev_bedroom'], prefix='fe')
    model_data = pd.concat([model_data, fe_dummies], axis=1)
    
    # Define model variables
    X = model_data[['treatment', 'baseline_kwh'] + list(fe_dummies.columns)]
    y = model_data[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Calculate 95% confidence interval
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. N = {len(model_data)}"
    
    # Decision notes
    decision_notes = [
        f"Model includes fixed effects for development and bedroom block combinations",
        f"Sample size: {len(model_data)} units"
    ]
    
    # Return result object
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(len(model_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": decision_notes
    }

# Run regressions for both outcomes
results = []

# One week outcome
week1_result = run_regression('week1_kwh', 'week1', 'Average daily energy use reduction in the week after receiving feedback letter')
results.append(week1_result)

# Eight week outcome
week8_result = run_regression('week8_kwh', 'week8', 'Average daily energy use reduction over eight weeks after receiving feedback letters')
results.append(week8_result)

# Print results as JSON
print(json.dumps(results))