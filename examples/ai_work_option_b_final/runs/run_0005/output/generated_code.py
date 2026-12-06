import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_final/runs/run_0005/input/raw_data/hud_energy.xlsx')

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

# Create block variable for fixed effects (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For one-week analysis
week1_df = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])

# Calculate average daily energy use for one week
# Assuming 7-day period, so divide by 7
week1_df['avg_daily_week1'] = week1_df['week1_kwh'] / 7

# For eight-week analysis
week8_df = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])

# Calculate average daily energy use for eight weeks
# Assuming 56-day period, so divide by 56
week8_df['avg_daily_week8'] = week8_df['week8_kwh'] / 56

# Define model formula components
X_vars_week1 = ['treatment', 'baseline_kwh']
X_vars_week8 = ['treatment', 'baseline_kwh']

# Fit models using OLS with HC2 robust standard errors
def fit_model_with_robust_se(df, y_var, x_vars, block_vars):
    # Create dummy variables for blocks
    blocks = pd.get_dummies(df[block_vars], prefix='block')
    
    # Prepare X matrix
    X = df[x_vars].copy()
    X = pd.concat([X, blocks], axis=1)
    
    # Prepare Y vector
    y = df[y_var]
    
    # Drop any rows with NaN in key variables
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y_var]
    X_clean = clean_data[x_vars + list(blocks.columns)]
    
    # Fit OLS model
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    if coef_name in results.params.index:
        est = results.params[coef_name]
        se = results.bse[coef_name]
        pval = results.pvalues[coef_name]
        
        # Confidence interval
        ci_lower = results.conf_int().loc[coef_name, 0]
        ci_upper = results.conf_int().loc[coef_name, 1]
        
        # Number of observations
        n_obs = len(y_clean)
        
        # Model summary
        model_summary = f"OLS regression with {len(block_vars)} block fixed effects"
        
        # Decision notes
        decision_notes = [
            "Model uses robust (HC2) standard errors",
            "Block fixed effects included: development x bedroom size group",
            "Baseline energy use included as covariate",
            "Missing data handled by listwise deletion"
        ]
        
        return {
            "outcome": y_var,
            "estimate": float(est),
            "standard_error": float(se),
            "p_value": float(pval),
            "n_analytic": int(n_obs),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": "Average Intent-to-Treat Effect",
            "decision_notes": decision_notes
        }
    else:
        return None

# Run analyses
result_week1 = fit_model_with_robust_se(week1_df, 'avg_daily_week1', X_vars_week1, ['block'])
result_week8 = fit_model_with_robust_se(week8_df, 'avg_daily_week8', X_vars_week8, ['block'])

# Output results as JSON array
results = []
if result_week1:
    results.append(result_week1)
if result_week8:
    results.append(result_week8)

print(json.dumps(results))