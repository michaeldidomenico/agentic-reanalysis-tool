import math
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0003/input/raw_data/hud_energy_calibration.csv')

# Define the model variables
covariates = ['baseline_kwh', 'missing_baseline']
treatment_var = 'treatment'
outcome_var = 'week8_kwh'

# Create a subset with all necessary variables
model_data = df[[treatment_var, outcome_var] + covariates].copy()

# Drop rows with missing values in any of the model variables
model_data = model_data.dropna()

# Prepare the design matrix
X = model_data[covariates + [treatment_var]]
X = sm.add_constant(X)  # Add intercept
y = model_data[outcome_var]

# Fit the linear regression model with heteroskedasticity-robust standard errors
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
ci_lower = treatment_coef - stats.t.ppf(0.975, df=results.df_resid) * treatment_se
ci_upper = treatment_coef + stats.t.ppf(0.975, df=results.df_resid) * treatment_se

# Create model summary string
try:
    model_summary = results.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output the results as JSON
output = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pvalue),
    "n_analytic": int(results.nobs),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(output))