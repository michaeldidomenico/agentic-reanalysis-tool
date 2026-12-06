import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b/runs/run_0002/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5+ bedrooms
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define the outcome periods according to the plan
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# Calculate average daily energy use for one week
df['avg_daily_week1'] = df['week1_kwh'] / 7.0

# Calculate average daily energy use for eight week
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare data for analysis by removing missing outcomes
# For one-week analysis, remove rows where avg_daily_week1 is missing
df_week1 = df.dropna(subset=['avg_daily_week1'])

# For eight-week analysis, remove rows where avg_daily_week8 is missing
df_week8 = df.dropna(subset=['avg_daily_week8'])

# Create block fixed effects variables
df_week1['dev_block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['dev_block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Prepare regression models
results = []

# Model 1: One week outcome
model_vars_week1 = ['treatment', 'baseline_kwh', 'dev_block']
df_model_week1 = df_week1[model_vars_week1 + ['avg_daily_week1']].dropna()

# Add intercept manually for clarity
df_model_week1['intercept'] = 1

# Run OLS regression
y_week1 = df_model_week1['avg_daily_week1']
X_week1 = df_model_week1[['intercept', 'treatment', 'baseline_kwh']]

# Convert dev_block to dummy variables
dev_block_dummies = pd.get_dummies(df_model_week1['dev_block'], prefix='dev_block')
X_week1 = pd.concat([X_week1, dev_block_dummies], axis=1)

# Remove intercept column from X matrix
X_week1 = X_week1.drop(columns=['intercept'])

# Fit model
try:
    model_week1 = OLS(y_week1, X_week1).fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = model_week1.params['treatment']
    treatment_se = model_week1.bse['treatment']
    treatment_pval = model_week1.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Number of observations
    n_obs = len(y_week1)
    
    # Model summary
    model_summary = f"OLS model for one-week outcome: {model_week1.summary2().tables[1].to_string()}"
    
    # Decision notes
    decision_notes = [
        "Used HC2 robust standard errors",
        "Included development and bedroom block fixed effects",
        "Used baseline kWh as covariate"
    ]
    
    results.append({
        "outcome": "avg_daily_week1",
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average intent-to-treat effect of feedback letter on weekly energy use",
        "decision_notes": decision_notes
    })
except Exception as e:
    # If model fails, add placeholder result
    results.append({
        "outcome": "avg_daily_week1",
        "estimate": np.nan,
        "standard_error": np.nan,
        "p_value": np.nan,
        "n_analytic": 0,
        "confidence_interval": [np.nan, np.nan],
        "model_summary": f"Model failed to fit: {str(e)}",
        "estimand": "Average intent-to-treat effect of feedback letter on weekly energy use",
        "decision_notes": ["Model fitting failed"]
    })

# Model 2: Eight week outcome
model_vars_week8 = ['treatment', 'baseline_kwh', 'dev_block']
df_model_week8 = df_week8[model_vars_week8 + ['avg_daily_week8']].dropna()

# Add intercept manually for clarity
df_model_week8['intercept'] = 1

# Run OLS regression
y_week8 = df_model_week8['avg_daily_week8']
X_week8 = df_model_week8[['intercept', 'treatment', 'baseline_kwh']]

# Convert dev_block to dummy variables
dev_block_dummies = pd.get_dummies(df_model_week8['dev_block'], prefix='dev_block')
X_week8 = pd.concat([X_week8, dev_block_dummies], axis=1)

# Remove intercept column from X matrix
X_week8 = X_week8.drop(columns=['intercept'])

# Fit model
try:
    model_week8 = OLS(y_week8, X_week8).fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = model_week8.params['treatment']
    treatment_se = model_week8.bse['treatment']
    treatment_pval = model_week8.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Number of observations
    n_obs = len(y_week8)
    
    # Model summary
    model_summary = f"OLS model for eight-week outcome: {model_week8.summary2().tables[1].to_string()}"
    
    # Decision notes
    decision_notes = [
        "Used HC2 robust standard errors",
        "Included development and bedroom block fixed effects",
        "Used baseline kWh as covariate"
    ]
    
    results.append({
        "outcome": "avg_daily_week8",
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average intent-to-treat effect of feedback letters on eight-week energy use",
        "decision_notes": decision_notes
    })
except Exception as e:
    # If model fails, add placeholder result
    results.append({
        "outcome": "avg_daily_week8",
        "estimate": np.nan,
        "standard_error": np.nan,
        "p_value": np.nan,
        "n_analytic": 0,
        "confidence_interval": [np.nan, np.nan],
        "model_summary": f"Model failed to fit: {str(e)}",
        "estimand": "Average intent-to-treat effect of feedback letters on eight-week energy use",
        "decision_notes": ["Model fitting failed"]
    })

print(json.dumps(results))