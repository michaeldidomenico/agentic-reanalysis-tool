import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0020/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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

# Calculate average daily energy use for one week and eight week periods
# For one week: August 22 - August 28 (7 days)
# For eight week: August 22 - October 16 (56 days)
# Need to convert kWh to average daily kWh
df['avg_daily_week1'] = df['week1_kwh'] / 7
df['avg_daily_week8'] = df['week8_kwh'] / 56

# Prepare data for modeling
# Filter out units with missing data for the outcome periods
df_filtered_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
df_filtered_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])

# Create block fixed effects (development x bedroom_block)
df_filtered_week1['dev_bedroom'] = df_filtered_week1['development'].astype(str) + '_' + df_filtered_week1['bedroom_block'].astype(str)
df_filtered_week8['dev_bedroom'] = df_filtered_week8['development'].astype(str) + '_' + df_filtered_week8['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(df, outcome_var, estimand_name):
    # Prepare variables for regression
    y = df[outcome_var]
    X = df[['treatment', 'baseline_kwh', 'dev_bedroom']]
    
    # Drop rows with missing values in model variables
    model_data = pd.concat([y, X], axis=1).dropna()
    
    # Convert dev_bedroom to dummy variables
    dummies = pd.get_dummies(model_data['dev_bedroom'], prefix='dev_bedroom')
    
    # Combine outcome and predictors
    y_model = model_data[outcome_var]
    X_model = pd.concat([
        model_data[['treatment', 'baseline_kwh']], 
        dummies
    ], axis=1)
    
    # Run OLS regression
    model = OLS(y_model, X_model)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Calculate 95% CI
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}. Treatment effect: {coef:.4f} (SE: {se:.4f})"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {len(model_data)}",
        "Model includes treatment indicator, baseline energy use, and development by bedroom block fixed effects"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(len(model_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run both regressions
result_week1 = run_regression(df_filtered_week1, 'avg_daily_week1', 'Average daily energy use reduction in one week')
result_week8 = run_regression(df_filtered_week8, 'avg_daily_week8', 'Average daily energy use reduction in eight weeks')

# Output JSON array
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))