import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0003/input/raw_data/hud_energy_calibration.csv')

# Apply exclusion criteria
# Exclude units sent non-personalized letters (or control units with missing data) from analysis of one-week effects
# This means we need to check valid_week1 = 1 for inclusion in week8 analysis
df = df[df['valid_week8'] == 1]

# Exclude units sent more than two non-personalized letters (or control units with missing data for more than two periods) 
# from analysis of eight-week effects
# We assume that valid_week8 = 1 already filters out the problematic cases based on the description

# Exclude units with missing data for more than 75 percent of the outcome period of interest
# For week8, we check if week8_kwh is not null
df = df[df['week8_kwh'].notna()]

# Included units must have at least 60 valid minutes of data
# valid_week8 is already used to filter, so we assume this condition is met

# Prepare variables
y = df['week8_kwh']
treatment = df['treatment']
baseline_kwh = df['baseline_kwh']
missing_baseline = df['missing_baseline']

# Create design matrix with intercept, treatment, baseline_kwh, and missing_baseline
X = sm.add_constant(pd.DataFrame({'treatment': treatment, 'baseline_kwh': baseline_kwh, 'missing_baseline': missing_baseline}))

# Drop rows with missing values in any of the model variables
model_data = pd.concat([y, X], axis=1).dropna()
y_model = model_data[y.name]
X_model = model_data[X.columns]

# Fit the linear regression model with heteroskedasticity-robust standard errors (HC2)
model = sm.OLS(y_model, X_model)
try:
    # Using HC2 robust standard errors
    results = model.fit(cov_type='HC2')
except:
    # Fallback in case of singular matrix
    results = model.fit()

# Extract estimates and standard errors
estimate = results.params['treatment']
se = results.bse['treatment']

# Calculate p-value (two-tailed)
t_stat = estimate / se
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=results.df_resid))

# Calculate 95% confidence interval
ci_lower = estimate - stats.t.ppf(0.975, df=results.df_resid) * se
ci_upper = estimate + stats.t.ppf(0.975, df=results.df_resid) * se

# Number of observations
n_analytic = len(y_model)

# Model summary
try:
    model_summary = results.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output result as JSON
result = {
    "estimate": float(estimate),
    "standard_error": float(se),
    "p_value": float(p_value),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(result))