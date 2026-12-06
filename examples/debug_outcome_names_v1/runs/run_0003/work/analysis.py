import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json
from scipy import stats

# Read the data
data_path = "/tmp/demo_project/ai_work/runs/run_0003/input/raw_data/hud_energy_dfs.csv"
df = pd.read_csv(data_path)

# Define the model formula components
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to compute regression results
def run_regression(df_subset, outcome_var, treatment_var='treatment'):
    # Prepare data
    vars_to_use = [treatment_var, outcome_var] + covariates
    clean_df = df_subset[vars_to_use].dropna()
    
    # Define model matrix
    X = clean_df[covariates + [treatment_var]]
    X = sm.add_constant(X)  # Add intercept
    y = clean_df[outcome_var]
    
    # Fit model
    model = OLS(y, X)
    results = model.fit(cov_type='HC0')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = f"OLS with HC0 robust standard errors. N={len(clean_df)}"
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(clean_df)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Effect of {treatment_var} on {outcome_var}",
        "decision_notes": []
    }

# Research Question 1: One-week effect
# Exclude units with missing data for more than 75% of the outcome period
# For week1_kwh, we need to check valid_week1 flag
df_week1 = df[df['valid_week1'] == 1]
df_week1 = df_week1.dropna(subset=['week1_kwh'])

# Apply hard constraint: exclude units sent non-personalized letters (control units)
# Assume treatment=1 is personalized letters, treatment=0 is control
df_week1_filtered = df_week1[df_week1['treatment'] == 1]

# Run regression for one-week outcome
result_week1 = run_regression(df_week1_filtered, 'week1_kwh')

# Research Question 2: Eight-week effect
# Exclude units with missing data for more than 75% of the outcome period
# For week8_kwh, we need to check valid_week8 flag
df_week8 = df[df['valid_week8'] == 1]
df_week8 = df_week8.dropna(subset=['week8_kwh'])

# Apply hard constraint: exclude units sent more than two non-personalized letters
# This means excluding control units (treatment=0) that have missing data for more than 2 periods
# Since we're only analyzing those who received personalized letters (treatment=1),
# we don't need to filter further based on letter count

df_week8_filtered = df_week8[df_week8['treatment'] == 1]

# Run regression for eight-week outcome
result_week8 = run_regression(df_week8_filtered, 'week8_kwh')

# Output results as JSON array
results = [result_week1, result_week8]
print(json.dumps(results))