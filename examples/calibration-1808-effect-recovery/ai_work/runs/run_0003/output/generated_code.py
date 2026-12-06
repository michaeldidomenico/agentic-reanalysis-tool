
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
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0003/input/raw_data/hud_energy_calibration.csv"
df = pd.read_csv(data_path)

# Prepare the dataset for analysis
# The analysis requires:
# - treatment variable (already binary 0/1)
# - baseline_kwh as outcome
# - missing_baseline as covariate
# - Other covariates mentioned in the spec: baseline_kwh, missing_baseline

# Drop rows with missing values in key variables
variables_for_model = ['treatment', 'baseline_kwh', 'missing_baseline']
df_clean = df[variables_for_model].dropna()

# Fit linear regression model
X = df_clean[['treatment', 'baseline_kwh', 'missing_baseline']]
X = sm.add_constant(X)  # Add intercept
y = df_clean['baseline_kwh']

# Fit OLS model with heteroskedasticity-robust standard errors (HC2)
model = sm.OLS(y, X).fit(cov_type='HC2')

# Extract results
treatment_coef = model.params['treatment']
treatment_se = model.bse['treatment']
treatment_pval = model.pvalues['treatment']

# Calculate 95% confidence interval
alpha = 0.05
z_critical = stats.norm.ppf(1 - alpha/2)
ci_lower = treatment_coef - z_critical * treatment_se
ci_upper = treatment_coef + z_critical * treatment_se

# Prepare model summary
try:
    model_summary = (_safe_summary(model))
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output results as JSON
result = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pval),
    "n_analytic": int(len(df_clean)),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(result))