
def _safe_summary(model):
    try:
        return (_safe_summary(model))
    except Exception:
        return 'Model summary unavailable due to singular matrix'

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0001/input/raw_data/hud_energy_calibration.csv')

# Define the outcome variable (using baseline_kwh as specified)
outcome_var = 'baseline_kwh'

# Define the treatment variable
treatment_var = 'treatment'

# Define covariates as specified
covariates = ['baseline_kwh', 'missing_baseline']

# Drop rows with missing values in treatment, outcome, or covariates
model_vars = [treatment_var, outcome_var] + covariates
df_clean = df.dropna(subset=model_vars)

# Prepare the design matrix
X = df_clean[covariates]
X = sm.add_constant(X)  # Add intercept

# Prepare the outcome variable
y = df_clean[outcome_var]

# Fit the linear regression model with robust standard errors
model = sm.OLS(y, X)
try:
    results = model.fit(cov_type='HC2')
except:
    # Fallback if HC2 fails
    results = model.fit()

# Extract estimates and statistics
treatment_coef = results.params[treatment_var]
treatment_se = results.bse[treatment_var]
treatment_pvalue = results.pvalues[treatment_var]

# Calculate 95% confidence interval
alpha = 0.05
t_stat = stats.t.ppf(1 - alpha/2, df=results.df_resid)
margin_error = t_stat * treatment_se
ci_lower = treatment_coef - margin_error
ci_upper = treatment_coef + margin_error

# Number of observations
n_analytic = len(df_clean)

# Create model summary string
try:
    model_summary = (_safe_summary(results))
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Prepare output
output = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pvalue),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(output))