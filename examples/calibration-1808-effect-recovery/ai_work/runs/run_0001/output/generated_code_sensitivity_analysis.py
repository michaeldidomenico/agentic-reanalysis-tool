import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
import math

# Read the data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/calibration-1808-effect-recovery/ai_work/runs/run_0001/input/raw_data/hud_energy_calibration.csv"
df = pd.read_csv(data_path)

# Define variables
outcome = 'baseline_kwh'
treatment = 'treatment'
covariates = ['baseline_kwh', 'missing_baseline']

# Ensure the treatment variable is binary (0=control, 1=treatment)
df[treatment] = df[treatment].astype(int)

# Create indicator for missing baseline (as specified in the analysis)
df['missing_baseline'] = df['baseline_kwh'].isna().astype(int)

# Drop rows where outcome or treatment is missing
df_clean = df.dropna(subset=[outcome, treatment])

# Ensure covariates are present in the dataset
available_covariates = [col for col in covariates if col in df_clean.columns]
X = df_clean[available_covariates]
y = df_clean[outcome]

# Add constant term for intercept
X = sm.add_constant(X)

# Fit linear regression model with HC2 robust standard errors
try:
    model = sm.OLS(y, X).fit(cov_type='HC2')
except Exception:
    # Fallback in case of singular matrix issues
    model = None

if model is None:
    # If model fails, compute basic statistics manually
    estimate = np.nan
    se = np.nan
    p_value = np.nan
    n_analytic = 0
    ci = [np.nan, np.nan]
    model_summary = "Model summary unavailable due to singular matrix"
else:
    # Extract coefficient for treatment
    estimate = model.params[treatment]
    se = model.bse[treatment]
    t_stat = model.tvalues[treatment]
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=model.df_resid))
    
    # Confidence interval (95%)
    alpha = 0.05
    t_critical = stats.t.ppf(1 - alpha/2, df=model.df_resid)
    margin_error = t_critical * se
    ci = [estimate - margin_error, estimate + margin_error]
    
    # Number of observations
    n_analytic = model.nobs
    
    # Model summary
    try:
        model_summary = model.summary().as_text()
    except:
        model_summary = "Model summary unavailable due to singular matrix"

# Prepare output
result = {
    "estimate": float(estimate),
    "standard_error": float(se),
    "p_value": float(p_value),
    "n_analytic": int(n_analytic),
    "confidence_interval": [float(ci[0]), float(ci[1])],
    "model_summary": model_summary
}

print(json.dumps(result))