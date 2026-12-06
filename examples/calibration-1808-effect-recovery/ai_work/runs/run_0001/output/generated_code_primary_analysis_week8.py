import math
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0001/input/raw_data/hud_energy_calibration.csv')

# Apply exclusion criteria
# Exclude units sent non-personalized letters (or control units with missing data for more than two periods)
# This means we exclude units where treatment == 0 AND missing_baseline == 1
df_filtered = df[(df['treatment'] == 1) | (df['missing_baseline'] == 0)]

# Exclude units with missing data for more than 75 percent of the outcome period
# For week8_kwh, we check if valid_week8 == 0 (missing)
# We also need to ensure baseline_kwh is not missing
df_filtered = df_filtered.dropna(subset=['baseline_kwh'])

# Keep only observations where week8_kwh is valid (valid_week8 == 1)
df_filtered = df_filtered[df_filtered['valid_week8'] == 1]

# Create outcome variable: difference between week8 and baseline
df_filtered['outcome'] = df_filtered['week8_kwh'] - df_filtered['baseline_kwh']

# Define model variables
X = df_filtered[['treatment', 'baseline_kwh', 'missing_baseline']]
y = df_filtered['outcome']

# Add constant term
X = sm.add_constant(X)

# Fit linear regression model with HC2 robust standard errors
model = sm.OLS(y, X).fit(cov_type='HC2')

# Extract results
treatment_coef = model.params['treatment']
treatment_se = model.bse['treatment']
treatment_pval = model.pvalues['treatment']

# Calculate 95% confidence interval
ci_lower = treatment_coef - 1.96 * treatment_se
ci_upper = treatment_coef + 1.96 * treatment_se

# Number of observations
n_analytic = len(df_filtered)

# Create model summary
try:
    model_summary = model.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Prepare output
result = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pval),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(result))