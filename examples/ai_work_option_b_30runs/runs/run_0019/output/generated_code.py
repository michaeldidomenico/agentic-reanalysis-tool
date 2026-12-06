import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0019/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For the one-week analysis
# Filter for valid week1 data (non-missing week1_kwh) and valid_week1 = 1
df_week1 = df[(df['week1_kwh'].notna()) & (df['valid_week1'] == 1)]

# Calculate average daily energy use for one week
# Based on plan, one week period is August 22-28, 2018 (7 days)
df_week1['avg_daily_week1'] = df_week1['week1_kwh'] / 7

# For the eight-week analysis
# Filter for valid week8 data (non-missing week8_kwh) and valid_week8 = 1
df_week8 = df[(df['week8_kwh'].notna()) & (df['valid_week8'] == 1)]

# Calculate average daily energy use for eight weeks
# Based on plan, eight week period is August 22 - October 16, 2018 (56 days)
df_week8['avg_daily_week8'] = df_week8['week8_kwh'] / 56

# Prepare data for regression models
# Model 1: One week outcome
model_data_week1 = df_week1[['avg_daily_week1', 'treatment', 'baseline_kwh', 'block']].copy()
model_data_week1 = model_data_week1.dropna()

# Model 2: Eight week outcome
model_data_week8 = df_week8[['avg_daily_week8', 'treatment', 'baseline_kwh', 'block']].copy()
model_data_week8 = model_data_week8.dropna()

# Function to run regression and return results
def run_regression(data, dep_var, treatment_var, covars, block_var):
    # Prepare design matrix
    X = data[[treatment_var] + covars + [block_var]].copy()
    
    # Create dummy variables for block
    X_dummies = pd.get_dummies(X, columns=[block_var], prefix='block', drop_first=True)
    
    # Add intercept
    X_dummies['intercept'] = 1
    
    # Get the column names for the design matrix
    X_cols = [col for col in X_dummies.columns if col != dep_var]
    y = data[dep_var]
    
    # Run OLS
    model = OLS(y, X_dummies[X_cols])
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    coef_name = treatment_var
    if coef_name not in results.params.index:
        # Try alternative naming
        coef_name = f"{treatment_var}[T.1]"
        
    estimate = results.params[coef_name] if coef_name in results.params.index else 0.0
    std_err = results.bse[coef_name] if coef_name in results.bse.index else 0.0
    p_value = results.pvalues[coef_name] if coef_name in results.pvalues.index else 1.0
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Number of observations
    n_obs = len(y)
    
    # Model summary
    model_summary = str(results.summary())
    
    return {
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": [
            "Used HC2 robust standard errors",
            "Block fixed effects included via dummy variables",
            "Baseline energy use included as covariate"
        ]
    }

# Run regressions
results = []

# One week outcome
week1_results = run_regression(
    model_data_week1,
    'avg_daily_week1',
    'treatment',
    ['baseline_kwh'],
    'block'
)

# Add outcome-specific information
week1_results["outcome"] = "avg_daily_week1"
results.append(week1_results)

# Eight week outcome
week8_results = run_regression(
    model_data_week8,
    'avg_daily_week8',
    'treatment',
    ['baseline_kwh'],
    'block'
)

# Add outcome-specific information
week8_results["outcome"] = "avg_daily_week8"
results.append(week8_results)

print(json.dumps(results))