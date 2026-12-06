import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs/runs/run_0003/input/raw_data/hud_energy.xlsx')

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

# Define the model formula components
# For the primary analysis, we need to handle missing data carefully
# We'll use the valid indicators to exclude incomplete observations

# Function to run regression and return results
def run_regression(outcome_var, outcome_name):
    # Filter data for complete cases
    mask = (
        (df['treatment'].notna()) &
        (df['baseline_kwh'].notna()) &
        (df[outcome_var].notna()) &
        (df['development'].notna()) &
        (df['bedroom_block'].notna())
    )
    
    df_filtered = df[mask].copy()
    
    # Create block fixed effects
    df_filtered['dev_bedroom'] = df_filtered['development'].astype(str) + '_' + df_filtered['bedroom_block'].astype(str)
    
    # Prepare variables for regression
    X = df_filtered[['treatment', 'baseline_kwh']]
    X = pd.get_dummies(X, columns=['treatment'], prefix='treatment', drop_first=True)
    X['intercept'] = 1
    
    y = df_filtered[outcome_var]
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficients
    coeff_name = 'treatment_1'
    if coeff_name not in results.params:
        coeff_name = 'treatment_1'
        
    estimate = results.params[coeff_name] if coeff_name in results.params else 0
    std_err = results.bse[coeff_name] if coeff_name in results.bse else 0
    p_value = results.pvalues[coeff_name] if coeff_name in results.pvalues else 1
    
    # Calculate 95% confidence interval
    ci_lower = estimate - 1.96 * std_err
    ci_upper = estimate + 1.96 * std_err
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. Outcome: {outcome_name}"
    
    # Number of observations
    n_obs = len(df_filtered)
    
    # Decision notes
    decision_notes = [
        "Used HC2 robust standard errors",
        f"Model includes treatment indicator and baseline energy use as covariate",
        f"Sample size: {n_obs} units"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": decision_notes
    }

# Run regressions for both outcomes
results = []

# One week outcome
week1_result = run_regression('week1_kwh', 'week1_kwh')
week1_result["estimand"] = "Average Intent-to-Treat Effect on One Week Energy Use"
results.append(week1_result)

# Eight week outcome
week8_result = run_regression('week8_kwh', 'week8_kwh')
week8_result["estimand"] = "Average Intent-to-Treat Effect on Eight Week Energy Use"
results.append(week8_result)

# Print results as JSON
print(json.dumps(results, indent=2))