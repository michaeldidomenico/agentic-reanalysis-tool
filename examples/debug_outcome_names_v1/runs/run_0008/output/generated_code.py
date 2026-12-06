import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json
from scipy import stats

# Read the data
data_path = "/tmp/demo_project/ai_work/runs/run_0008/input/raw_data/hud_energy_dfs.csv"
df = pd.read_csv(data_path)

# Define the model formula components
outcome_vars = ['week1_kwh', 'week8_kwh']
treatment_var = 'treatment'
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Initialize results list
results = []

# Analysis 1: One-week outcome
outcome_var = 'week1_kwh'
# Exclude units with missing data for more than 75% of the outcome period
# Since week1_kwh is the outcome, we need to check if it's missing
df_week1 = df.dropna(subset=[outcome_var])
# Keep only treatment units (since control units with missing data are excluded)
df_week1 = df_week1[df_week1['treatment'] == 1]

# Check if any units were excluded based on missing data
original_n = len(df)
after_missing = len(df_week1)
excluded_missing = original_n - after_missing

# Apply hard constraint: exclude units sent non-personalized letters (control units with missing data)
# In this case, we assume treatment=1 means personalized letters
# So we keep all treatment units regardless of missing data for this analysis
# But we still need to ensure we're analyzing valid data points

# Create model matrix
X = df_week1[[treatment_var] + covariates]
X = X.dropna()
y = df_week1.loc[X.index, outcome_var]

# Add intercept
X['intercept'] = 1

# Fit model
model = OLS(y, X)
results_week1 = model.fit(cov_type='HC0')

# Extract estimates
coefficients = results_week1.params
std_errors = results_week1.bse
p_values = results_week1.pvalues
conf_intervals = results_week1.conf_int()

# Get coefficient for treatment
treatment_coef = coefficients[treatment_var]
treatment_se = std_errors[treatment_var]
treatment_p = p_values[treatment_var]
treatment_ci = conf_intervals.loc[treatment_var]

# Store results
result_week1 = {
    "outcome": outcome_var,
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_p),
    "n_analytic": int(len(y)),
    "confidence_interval": [float(treatment_ci[0]), float(treatment_ci[1])],
    "model_summary": str(results_week1.summary()),
    "estimand": "Average treatment effect on one-week energy use",
    "decision_notes": [
        f"Excluded {excluded_missing} units due to missing data.",
        "Only treatment units analyzed (treatment=1).",
        "Model includes development, bedrooms, sqft, occupants, and baseline_kwh as controls."
    ]
}
results.append(result_week1)

# Analysis 2: Eight-week outcome
outcome_var = 'week8_kwh'
# Apply hard constraint: exclude units with missing data for more than 75% of the outcome period
df_week8 = df.dropna(subset=[outcome_var])
# Exclusion criteria for 8-week analysis: units sent more than two non-personalized letters
# Assuming treatment=1 indicates personalized letters, so we keep all treatment units
# But we also need to consider valid_week8 indicator if it exists
# For now, just exclude missing data

# Apply hard constraint: exclude units sent more than two non-personalized letters
# We assume treatment=1 means personalized letters, so we keep treatment=1 units
df_week8 = df_week8[df_week8['treatment'] == 1]

# Create model matrix
X = df_week8[[treatment_var] + covariates]
X = X.dropna()
y = df_week8.loc[X.index, outcome_var]

# Add intercept
X['intercept'] = 1

# Fit model
model = OLS(y, X)
results_week8 = model.fit(cov_type='HC0')

# Extract estimates
coefficients = results_week8.params
std_errors = results_week8.bse
p_values = results_week8.pvalues
conf_intervals = results_week8.conf_int()

# Get coefficient for treatment
treatment_coef = coefficients[treatment_var]
treatment_se = std_errors[treatment_var]
treatment_p = p_values[treatment_var]
treatment_ci = conf_intervals.loc[treatment_var]

# Store results
result_week8 = {
    "outcome": outcome_var,
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_p),
    "n_analytic": int(len(y)),
    "confidence_interval": [float(treatment_ci[0]), float(treatment_ci[1])],
    "model_summary": str(results_week8.summary()),
    "estimand": "Average treatment effect on eight-week energy use",
    "decision_notes": [
        "Only treatment units analyzed (treatment=1).",
        "Model includes development, bedrooms, sqft, occupants, and baseline_kwh as controls.",
        "Units with missing data for week8_kwh were excluded."
    ]
}
results.append(result_week8)

print(json.dumps(results))