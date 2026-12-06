import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0003/input/raw_data/hud_energy_calibration.csv')

# Define the outcome variable (week1_kwh) and treatment variable
outcome_var = 'week1_kwh'
treatment_var = 'treatment'

# Define covariates as specified
covariates = ['baseline_kwh', 'missing_baseline']

# Create a dataframe with all necessary variables
model_df = df[[outcome_var, treatment_var] + covariates].dropna()

# Prepare the design matrix
X = model_df[covariates + [treatment_var]]
X = sm.add_constant(X)  # Add intercept

# Outcome variable
y = model_df[outcome_var]

# Fit the linear regression model with robust standard errors
model = sm.OLS(y, X)
try:
    results = model.fit(cov_type='HC2')
except:
    # Fallback if there are issues with the model
    results = model.fit(cov_type='HC2', maxiter=1000)

# Extract estimates
treatment_coef = results.params[treatment_var]
treatment_se = results.bse[treatment_var]
treatment_pvalue = results.pvalues[treatment_var]

# Calculate 95% confidence interval
ci_lower = treatment_coef - 1.96 * treatment_se
ci_upper = treatment_coef + 1.96 * treatment_se

# Number of observations
n_analytic = len(y)

# Model summary
try:
    model_summary = results.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output JSON
output = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pvalue),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(output))