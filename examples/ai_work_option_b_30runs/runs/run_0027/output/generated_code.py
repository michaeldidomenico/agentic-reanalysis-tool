import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0027/input/raw_data/hud_energy.xlsx')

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

# Define function to run regression analysis
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare data
    model_data = df_subset[['treatment', 'baseline_kwh', 'bedroom_block', 'development']].copy()
    model_data['outcome'] = df_subset[outcome_var]
    
    # Drop rows with missing values in any model variable
    model_data = model_data.dropna()
    
    # Create block indicators (development by bedroom size group)
    model_data['dev_block'] = model_data['development'].astype(str) + '_' + model_data['bedroom_block'].astype(str)
    
    # Prepare design matrix
    X = pd.get_dummies(model_data[['treatment', 'baseline_kwh', 'dev_block']], drop_first=True)
    y = model_data['outcome']
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Calculate 95% confidence interval
    ci_lower = estimate - 1.96 * std_err
    ci_upper = estimate + 1.96 * std_err
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. N={len(model_data)}"
    
    # Decision notes
    decision_notes = [
        f"Model includes treatment indicator, baseline kWh, and development by bedroom block fixed effects",
        f"Sample size: {len(model_data)} units"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(model_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run primary analyses
results = []

# One-week outcome analysis
one_week_results = run_regression(
    df, 
    'week1_kwh', 
    'Average daily energy use reduction in one week after receiving first letter'
)
results.append(one_week_results)

# Eight-week outcome analysis
eight_week_results = run_regression(
    df, 
    'week8_kwh', 
    'Average daily energy use reduction in eight weeks after receiving four letters'
)
results.append(eight_week_results)

# Print results as JSON
print(json.dumps(results))