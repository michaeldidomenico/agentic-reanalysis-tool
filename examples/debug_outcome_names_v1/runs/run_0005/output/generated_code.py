import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json

# Read the data
data_path = "/tmp/demo_project/ai_work/runs/run_0005/input/raw_data/hud_energy_dfs.csv"
df = pd.read_csv(data_path)

# Define the model formula components
outcome_vars = ['week1_kwh', 'week8_kwh']
treatment_var = 'treatment'
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to compute confidence interval
def conf_int(params, stderr, alpha=0.05):
    z = 1.96  # 95% CI
    margin = z * stderr
    return [params - margin, params + margin]

# Results list
results = []

# Analysis 1: One-week effect
outcome = 'week1_kwh'
valid_col = 'valid_week1'

# Filter out units with missing data for more than 75% of the outcome period
# For week1_kwh, we need to check if valid_week1 == 1
df_filtered = df[df[valid_col] == 1].copy()

# Exclude units sent non-personalized letters (control units)
# Assuming treatment = 0 means control group
df_filtered = df_filtered[df_filtered[treatment_var] == 1]

# Drop any remaining missing values in model variables
model_vars = [outcome, treatment_var] + covariates
df_model = df_filtered[model_vars].dropna()

# Create model matrix
X = df_model[covariates + [treatment_var]]
X = X.assign(constant=1)  # Add intercept term

y = df_model[outcome]

# Fit OLS model
model = OLS(y, X).fit(cov_type='HC0')

# Extract coefficient for treatment
treatment_coef = model.params[treatment_var]
treatment_se = model.bse[treatment_var]
treatment_pval = model.pvalues[treatment_var]
ci = conf_int(treatment_coef, treatment_se)

# Store results
result = {
    "outcome": outcome,
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pval),
    "n_analytic": int(len(df_model)),
    "confidence_interval": ci,
    "model_summary": str(model.summary()),
    "estimand": "Average treatment effect on one-week energy use",
    "decision_notes": [
        "Used HC0 robust standard errors.",
        "Excluded control units (treatment=0) as per hard constraint.",
        "Only included units with valid_week1=1."
    ]
}
results.append(result)

# Analysis 2: Eight-week effect
outcome = 'week8_kwh'
valid_col = 'valid_week8'

# Filter out units with missing data for more than 75% of the outcome period
# For week8_kwh, we need to check if valid_week8 == 1
df_filtered = df[df[valid_col] == 1].copy()

# Exclude units sent more than two non-personalized letters
# Assuming treatment = 0 means control group or non-personalized letters
# For this analysis, we're excluding control units and those with missing data > 2 periods
# But since we already know that all units have valid_week8=1, we just filter on treatment
df_filtered = df_filtered[df_filtered[treatment_var] == 1]

# Drop any remaining missing values in model variables
model_vars = [outcome, treatment_var] + covariates
df_model = df_filtered[model_vars].dropna()

# Create model matrix
X = df_model[covariates + [treatment_var]]
X = X.assign(constant=1)  # Add intercept term

y = df_model[outcome]

# Fit OLS model
model = OLS(y, X).fit(cov_type='HC0')

# Extract coefficient for treatment
treatment_coef = model.params[treatment_var]
treatment_se = model.bse[treatment_var]
treatment_pval = model.pvalues[treatment_var]
ci = conf_int(treatment_coef, treatment_se)

# Store results
result = {
    "outcome": outcome,
    "estimate": float(treatment_coef),
    "standard_error": float(treatment_se),
    "p_value": float(treatment_pval),
    "n_analytic": int(len(df_model)),
    "confidence_interval": ci,
    "model_summary": str(model.summary()),
    "estimand": "Average treatment effect on eight-week energy use",
    "decision_notes": [
        "Used HC0 robust standard errors.",
        "Excluded control units (treatment=0) as per hard constraint.",
        "Only included units with valid_week8=1."
    ]
}
results.append(result)

print(json.dumps(results))