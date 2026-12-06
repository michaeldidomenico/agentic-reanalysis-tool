import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0001/input/raw_data/hud_energy_calibration.csv')

# Apply exclusion criteria
# 1. Exclude units sent non-personalized letters (or control units with missing data)
#    This means we exclude units where treatment == 0 AND missing_baseline == 1
df_filtered = df[(df['treatment'] == 1) | (df['missing_baseline'] == 0)]

# 2. Exclude units with missing data for more than 75% of the outcome period
#    We're interested in week1_kwh (one week after first letter)
#    Missing rate for week1_kwh is 0.3976, so we'll keep observations where week1_kwh is not null
df_filtered = df_filtered[df_filtered['week1_kwh'].notna()]

# Prepare variables
y = df_filtered['week1_kwh']
treatment = df_filtered['treatment']
baseline_kwh = df_filtered['baseline_kwh']
missing_baseline = df_filtered['missing_baseline']

# Create design matrix with intercept, treatment, baseline_kwh, and missing_baseline
X = sm.add_constant(pd.DataFrame({'treatment': treatment, 'baseline_kwh': baseline_kwh, 'missing_baseline': missing_baseline}))

# Fit linear regression model with HC2 robust standard errors
model = sm.OLS(y, X).fit(cov_type='HC2')

# Extract results
estimate = model.params['treatment']
std_err = model.bse['treatment']
t_stat = model.tvalues['treatment']
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=model.df_resid))

# Calculate 95% confidence interval
alpha = 0.05
ci_lower = estimate - stats.t.ppf(1 - alpha/2, df=model.df_resid) * std_err
ci_upper = estimate + stats.t.ppf(1 - alpha/2, df=model.df_resid) * std_err

# Number of observations in analytic sample
n_analytic = model.nobs

# Generate model summary
try:
    model_summary = model.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output results as JSON
result = {
    "estimate": float(estimate),
    "standard_error": float(std_err),
    "p_value": float(p_value),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(result))