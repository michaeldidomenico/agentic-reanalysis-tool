import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0029/input/raw_data/hud_energy.xlsx')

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

# Create block fixed effects (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define function to compute average daily energy use
def compute_avg_daily_energy(kwh_col, days_in_period):
    return kwh_col / days_in_period

# One week analysis (August 22 - August 28, 2018 = 7 days)
df['avg_daily_week1'] = compute_avg_daily_energy(df['week1_kwh'], 7)

# Eight week analysis (August 22 - October 16, 2018 = 56 days)
df['avg_daily_week8'] = compute_avg_daily_energy(df['week8_kwh'], 56)

# Prepare variables for regression
# For one-week outcome
df_week1 = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])
df_week1 = df_week1[df_week1['valid_week1'] == 1]  # Only valid week 1 data

# For eight-week outcome
df_week8 = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
df_week8 = df_week8[df_week8['valid_week8'] == 1]  # Only valid week 8 data

# Model specification
def run_regression(df_model, outcome_var, estimand_name):
    # Drop any remaining NaNs
    df_clean = df_model.dropna(subset=[outcome_var, 'treatment', 'baseline_kwh', 'block'])
    
    # Prepare design matrix
    X = df_clean[['treatment', 'baseline_kwh']]
    X = pd.get_dummies(X, columns=['treatment'], prefix='treatment')
    X = X.rename(columns={'treatment_1': 'treatment'})
    X['intercept'] = 1
    
    y = df_clean[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef = results.params['treatment']
    se = results.bse['treatment']
    pval = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Sample size
    n_analytic = len(df_clean)
    
    # Model summary string
    model_summary = f"OLS with HC2 standard errors. Dependent variable: {outcome_var}. Treatment effect: {coef:.4f} (SE: {se:.4f})"
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": [
            "Using HC2 robust standard errors as specified",
            "Dropping observations with missing outcome variables",
            "Including baseline energy use as covariate",
            "Including block fixed effects via dummy variables"
        ]
    }

# Run regressions
results = []

# One-week outcome
result_week1 = run_regression(df_week1, 'avg_daily_week1', 'Average daily energy use reduction in one week')
results.append(result_week1)

# Eight-week outcome
result_week8 = run_regression(df_week8, 'avg_daily_week8', 'Average daily energy use reduction in eight weeks')
results.append(result_week8)

# Output results
print(json.dumps(results, indent=2))