import math
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0001/input/raw_data/hud_energy_calibration.csv')

# Define the outcome variable - we'll use week8_kwh as specified in the exploratory analysis
# since it's the outcome period
outcome_var = 'week8_kwh'

# Define the treatment variable
treatment_var = 'treatment'

# Define covariates
covariates = ['baseline_kwh', 'missing_baseline']

# Create a subset of the data with all necessary variables
model_data = df[[treatment_var, outcome_var] + covariates].dropna()

# Prepare the design matrix
X = model_data[covariates]
X = sm.add_constant(X)  # Add intercept

# Prepare the outcome variable
y = model_data[outcome_var]

# Fit the linear regression model with heteroskedasticity-robust standard errors
model = sm.OLS(y, X)
try:
    # Using HC2 robust standard errors
    results = model.fit(cov_type='HC2')
except Exception:
    # Fallback if there are issues with the model fit
    results = model.fit()

# Extract estimates and statistics
treatment_coef = results.params[treatment_var]
treatment_se = results.bse[treatment_var]
treatment_pvalue = results.pvalues[treatment_var]

# Calculate 95% confidence interval
alpha = 0.05
critical_value = stats.norm.ppf(1 - alpha/2)
ci_lower = treatment_coef - critical_value * treatment_se
ci_upper = treatment_coef + critical_value * treatment_se

# Number of observations
n_analytic = len(model_data)

# Create model summary string
try:
    model_summary = results.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output as JSON
output = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pvalue),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(output))