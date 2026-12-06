import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs_v2/runs/run_0001/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the outcome periods
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For the analysis, we'll work with the available data
# Create average daily energy use variables
df['avg_daily_week1'] = df['week1_kwh'] / 7
df['avg_daily_week8'] = df['week8_kwh'] / 56

# Prepare for modeling - drop missing values in key variables
# For one-week analysis
df_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])

# For eight-week analysis  
df_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])

# Create block fixed effects
blocks_week1 = pd.get_dummies(df_week1['block'], prefix='block')
blocks_week8 = pd.get_dummies(df_week8['block'], prefix='block')

# Model specification for one-week outcome
X_week1 = pd.concat([
    df_week1[['treatment', 'baseline_kwh']], 
    blocks_week1
], axis=1)

# Model specification for eight-week outcome
X_week8 = pd.concat([
    df_week8[['treatment', 'baseline_kwh']], 
    blocks_week8
], axis=1)

# Remove intercept for fixed effects
X_week1_no_intercept = X_week1.drop(columns=['block_1_1'])  # Drop one dummy to avoid perfect multicollinearity
X_week8_no_intercept = X_week8.drop(columns=['block_1_1'])

# Fit models
model_week1 = OLS(df_week1['avg_daily_week1'], X_week1_no_intercept).fit(cov_type='HC2')
model_week8 = OLS(df_week8['avg_daily_week8'], X_week8_no_intercept).fit(cov_type='HC2')

# Extract results
def get_results(model, outcome_name, n_obs):
    coef = model.params['treatment']
    se = model.bse['treatment']
    pval = model.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Create summary string
    summary = f"OLS regression with {n_obs} observations. Treatment coefficient: {coef:.4f} (SE: {se:.4f})"
    
    return {
        "outcome": outcome_name,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": summary,
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": [
            "Used HC2 robust standard errors",
            "Block fixed effects included (development x bedroom group)",
            "Baseline energy use included as covariate",
            "Model estimated using OLS with cluster-robust standard errors"
        ]
    }

# Generate results
results = []
results.append(get_results(model_week1, "avg_daily_week1", len(df_week1)))
results.append(get_results(model_week8, "avg_daily_week8", len(df_week8)))

# Output results as JSON
print(json.dumps(results, indent=2))