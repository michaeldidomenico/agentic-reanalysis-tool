import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0013/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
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

# Use the existing week1_kwh and week8_kwh columns directly
# These already appear to be average daily energy use values
df['week1_avg_daily'] = df['week1_kwh']
df['week8_avg_daily'] = df['week8_kwh']

# Apply exclusions based on missing data for primary analysis
# For one-week analysis, exclude units with valid_week1 == 0
df_one_week = df[df['valid_week1'] == 1].copy()

# For eight-week analysis, exclude units with valid_week8 == 0  
df_eight_week = df[df['valid_week8'] == 1].copy()

# Prepare results list
results = []

# Function to run regression and return results
def run_regression(df_subset, y_var, estimand_name, outcome_name):
    # Drop rows with missing values in key variables
    model_df = df_subset[['treatment', 'baseline_kwh', 'block', y_var]].dropna()
    
    # Create dummy variables for blocks (excluding one reference)
    block_dummies = pd.get_dummies(model_df['block'], prefix='block', drop_first=True)
    
    # Prepare X matrix
    X = pd.concat([model_df[['treatment', 'baseline_kwh']], block_dummies], axis=1)
    y = model_df[y_var]
    
    # Run regression
    model = OLS(y, X)
    results_reg = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment effect)
    coef = results_reg.params['treatment']
    se = results_reg.bse['treatment']
    pval = results_reg.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = results_reg.conf_int().loc['treatment', 0]
    ci_upper = results_reg.conf_int().loc['treatment', 1]
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. N={len(model_df)}, R-squared={results_reg.rsquared:.4f}"
    
    # Decision notes
    decision_notes = [
        f"Estimand: {estimand_name}",
        f"Outcome variable: {outcome_name}",
        f"Sample size: {len(model_df)}",
        "Used HC2 robust standard errors",
        "Block fixed effects included"
    ]
    
    return {
        "outcome": outcome_name,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(len(model_df)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run one-week analysis
result_one_week = run_regression(df_one_week, 'week1_avg_daily', 'Average Intent-to-Treat Effect (Week 1)', 'week1_avg_daily')
results.append(result_one_week)

# Run eight-week analysis  
result_eight_week = run_regression(df_eight_week, 'week8_avg_daily', 'Average Intent-to-Treat Effect (Week 8)', 'week8_avg_daily')
results.append(result_eight_week)

# Print JSON output
print(json.dumps(results, indent=2))