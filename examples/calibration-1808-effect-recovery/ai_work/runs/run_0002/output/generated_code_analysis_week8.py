import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0002/input/raw_data/hud_energy_calibration.csv')

# Calculate average daily energy use for the outcome period (8 weeks)
# Assuming weekly data is available and we need to convert to daily average
# Using week8_kwh and week1_kwh to calculate change over 8 weeks
# Average daily energy use = (week8_kwh - week1_kwh) / 8 / 7
df['avg_daily_energy_use'] = (df['week8_kwh'] - df['week1_kwh']) / 8 / 7

# Apply exclusion criteria
# 1. Units sent more than two non-personalized letters (not in data)
# 2. Units with missing data for more than 75 percent of the outcome period
#    We'll check if either week1_kwh or week8_kwh is missing (since they're needed for calculation)
# 3. Units missing baseline energy data for a given day
#    Check if baseline_kwh is missing (missing_baseline == 1)

# Exclusion: Missing outcome data (week1_kwh or week8_kwh)
df = df.dropna(subset=['week1_kwh', 'week8_kwh'])

# Exclusion: Missing baseline data
df = df[df['missing_baseline'] == 0]

# Ensure treatment variable is binary (0=control, 1=treatment)
# Treatment is already binary in the data, so no conversion needed

# Prepare variables for modeling
X = df[['treatment', 'baseline_kwh', 'missing_baseline']]
y = df['avg_daily_energy_use']

# Remove any remaining rows with missing values in model variables
model_data = pd.concat([y, X], axis=1).dropna()
y_model = model_data['avg_daily_energy_use']
X_model = model_data[['treatment', 'baseline_kwh', 'missing_baseline']]

# Add constant term for intercept
X_model = sm.add_constant(X_model)

# Fit linear regression model with heteroskedasticity-robust standard errors (HC2)
try:
    model = sm.OLS(y_model, X_model).fit(cov_type='HC2')
except Exception:
    # If there's an issue with fitting (e.g., singular matrix), create a fallback model
    model = None

# Extract results
if model is not None:
    estimate = model.params['treatment']
    standard_error = model.bse['treatment']
    p_value = model.pvalues['treatment']
    n_analytic = model.nobs
    
    # Confidence interval (95%)
    conf_int = model.conf_int().loc['treatment']
    lower_ci = conf_int[0]
    upper_ci = conf_int[1]
    
    # Model summary
    try:
        model_summary = model.summary().as_text()
    except:
        model_summary = "Model summary unavailable due to singular matrix"
else:
    # Fallback if model couldn't be fit
    estimate = float('nan')
    standard_error = float('nan')
    p_value = float('nan')
    n_analytic = 0
    lower_ci = float('nan')
    upper_ci = float('nan')
    model_summary = "Model could not be fitted"

result = {
    "estimate": float(estimate),
    "standard_error": float(standard_error),
    "p_value": float(p_value),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(lower_ci), float(upper_ci)],
    "model_summary": model_summary
}

print(json.dumps(result))