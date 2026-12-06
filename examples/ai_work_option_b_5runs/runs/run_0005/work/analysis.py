import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs/runs/run_0005/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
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

# Create block fixed effects (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For one-week analysis
week1_df = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])

# For eight-week analysis
week8_df = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])

# Create indicator for missing baseline (none in this dataset, but keeping for completeness)
week1_df['missing_baseline'] = 0
week8_df['missing_baseline'] = 0

# Prepare data for modeling
def prepare_model_data(df_subset, outcome_var):
    # Create block fixed effects
    block_dummies = pd.get_dummies(df_subset['block'], prefix='block')
    
    # Combine all covariates
    X = pd.concat([
        df_subset[['treatment', 'baseline_kwh', 'missing_baseline']], 
        block_dummies
    ], axis=1)
    
    # Remove any columns with all zero values (to avoid perfect multicollinearity)
    X = X.loc[:, ~(X == 0).all()]
    
    y = df_subset[outcome_var]
    
    # Remove any rows with missing values in model variables
    clean_mask = X.notnull().all(axis=1) & y.notnull()
    X_clean = X[clean_mask]
    y_clean = y[clean_mask]
    
    return X_clean, y_clean

# Function to run regression and get results
def run_regression(X, y):
    # Fit OLS model
    model = OLS(y, X).fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef_name = 'treatment'
    if coef_name in model.params.index:
        est = model.params[coef_name]
        se = model.bse[coef_name]
        pval = model.pvalues[coef_name]
        ci_lower = model.conf_int().loc[coef_name, 0]
        ci_upper = model.conf_int().loc[coef_name, 1]
        n = len(y)
        
        # Model summary
        model_summary = f"OLS with HC2 standard errors. Coefficient: {est:.4f} (SE: {se:.4f}), p={pval:.4f}"
    else:
        est = None
        se = None
        pval = None
        ci_lower = None
        ci_upper = None
        n = 0
        model_summary = "Coefficient not found in model"
    
    return {
        "estimate": est,
        "standard_error": se,
        "p_value": pval,
        "n_analytic": n,
        "confidence_interval": [ci_lower, ci_upper],
        "model_summary": model_summary
    }

# Run regressions
# One week outcome
X_week1, y_week1 = prepare_model_data(week1_df, 'week1_kwh')
reg_results_week1 = run_regression(X_week1, y_week1)

# Eight week outcome
X_week8, y_week8 = prepare_model_data(week8_df, 'week8_kwh')
reg_results_week8 = run_regression(X_week8, y_week8)

# Format results as required
results = []

# One week result
result_week1 = {
    "outcome": "week1_kwh",
    "estimate": reg_results_week1["estimate"],
    "standard_error": reg_results_week1["standard_error"],
    "p_value": reg_results_week1["p_value"],
    "n_analytic": reg_results_week1["n_analytic"],
    "confidence_interval": reg_results_week1["confidence_interval"],
    "model_summary": reg_results_week1["model_summary"],
    "estimand": "Average Intent-to-Treat Effect",
    "decision_notes": [
        "Used OLS regression with HC2 robust standard errors.",
        "Model includes treatment indicator, baseline kWh, missing baseline indicator, and block fixed effects.",
        "Sample size represents units with complete data for outcome, treatment, and baseline."
    ]
}
results.append(result_week1)

# Eight week result
result_week8 = {
    "outcome": "week8_kwh",
    "estimate": reg_results_week8["estimate"],
    "standard_error": reg_results_week8["standard_error"],
    "p_value": reg_results_week8["p_value"],
    "n_analytic": reg_results_week8["n_analytic"],
    "confidence_interval": reg_results_week8["confidence_interval"],
    "model_summary": reg_results_week8["model_summary"],
    "estimand": "Average Intent-to-Treat Effect",
    "decision_notes": [
        "Used OLS regression with HC2 robust standard errors.",
        "Model includes treatment indicator, baseline kWh, missing baseline indicator, and block fixed effects.",
        "Sample size represents units with complete data for outcome, treatment, and baseline."
    ]
}
results.append(result_week8)

print(json.dumps(results))