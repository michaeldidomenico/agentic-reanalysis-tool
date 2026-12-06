import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0003/input/raw_data/hud_energy_calibration.csv')

# Apply exclusion criteria
# 1. Units sent non-personalized letters (or control units with missing data) will be excluded
#    from analysis of one-week effects.
# This means we exclude units where treatment == 0 AND missing_baseline == 1
df = df[~((df['treatment'] == 0) & (df['missing_baseline'] == 1))]

# 2. Units with missing data for more than 75 percent of the outcome period of interest
#    (we're looking at week1_kwh, so we check if week1_kwh is null)
missing_threshold = 0.75
df = df[df['week1_kwh'].notna()]

# 3. Included units must have at least 60 valid minutes of data (valid_week1 == 1)
df = df[df['valid_week1'] == 1]

# Prepare variables for modeling
y = df['week1_kwh']
X = df[['treatment', 'baseline_kwh', 'missing_baseline']]
X = sm.add_constant(X)  # Add intercept term

# Drop rows with any missing values in model variables
clean_data = X.join(y).dropna()
y_clean = clean_data['week1_kwh']
X_clean = clean_data[['const', 'treatment', 'baseline_kwh', 'missing_baseline']]

# Fit linear regression with heteroskedasticity-robust standard errors
model = sm.OLS(y_clean, X_clean)
try:
    results = model.fit(cov_type='HC2')
except:
    # Fallback if there are issues with the model
    results = model.fit()

# Extract estimates and statistics
treatment_coef = results.params['treatment']
treatment_se = results.bse['treatment']

# Calculate p-value (two-tailed)
t_stat = treatment_coef / treatment_se
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=results.df_resid))

# Calculate 95% confidence interval
alpha = 0.05
ci_lower = treatment_coef - stats.t.ppf(1 - alpha/2, df=results.df_resid) * treatment_se
ci_upper = treatment_coef + stats.t.ppf(1 - alpha/2, df=results.df_resid) * treatment_se

# Number of observations
n_analytic = len(y_clean)

# Create model summary string
try:
    model_summary = results.summary().as_text()
except:
    model_summary = "Model summary unavailable due to singular matrix"

# Output JSON
output = {
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(p_value),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci_lower), float(ci_upper)],
    "model_summary": model_summary
}

print(json.dumps(output))