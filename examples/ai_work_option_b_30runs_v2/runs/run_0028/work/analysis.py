import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0028/input/raw_data/hud_energy.xlsx')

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

# Prepare for analysis - handle missing data appropriately
# For primary analysis, we need complete cases for the outcome variables
# But we'll also need to consider the valid indicators for week1 and week8

# Filter data for analysis based on valid indicators
# According to the plan, for one-week analysis, exclude units with missing data for more than 75% of the period
# Since we don't have detailed minute-level data, we'll use the fact that we have valid_week1 and valid_week8 columns
# and that the data has been preprocessed to indicate validity

# For week1 analysis, we want units with valid_week1 = 1 (assuming 1 means valid)
df_week1 = df[df['valid_week1'] == 1].copy()

# For week8 analysis, we want units with valid_week8 = 1
df_week8 = df[df['valid_week8'] == 1].copy()

# Define the regression function
def run_regression(data, outcome_var, treatment_var='treatment', covariates=None):
    """
    Run a linear regression with HC2 standard errors
    """
    # Prepare the model matrix
    y = data[outcome_var]
    
    # Create design matrix X
    X = data[[treatment_var]]
    
    if covariates:
        for cov in covariates:
            X[cov] = data[cov]
            
    # Add constant term
    X = sm.add_constant(X)
    
    # Remove any rows with missing values in outcome or predictors
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y.name]
    X_clean = clean_data.drop(columns=[y.name])
    
    # Run OLS
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract results
    coef = results.params[treatment_var]
    se = results.bse[treatment_var]
    pval = results.pvalues[treatment_var]
    ci = results.conf_int().loc[treatment_var]
    
    return {
        'estimate': float(coef),
        'standard_error': float(se),
        'p_value': float(pval),
        'n_analytic': int(len(clean_data)),
        'confidence_interval': [float(ci[0]), float(ci[1])],
        'model_summary': str(results.summary()),
        'estimand': f"Average ITT effect of treatment on {outcome_var}",
        'decision_notes': [
            f"Regression using {len(clean_data)} observations",
            "Using heteroskedasticity-robust (HC2) standard errors"
        ]
    }

# Run regressions for both outcomes
import statsmodels.api as sm

# Week 1 Analysis
week1_results = run_regression(
    df_week1,
    'week1_kwh',
    covariates=['baseline_kwh']
)

# Week 8 Analysis  
week8_results = run_regression(
    df_week8,
    'week8_kwh',
    covariates=['baseline_kwh']
)

# Format results as required
results = [
    {
        "outcome": "week1_kwh",
        "estimate": week1_results['estimate'],
        "standard_error": week1_results['standard_error'],
        "p_value": week1_results['p_value'],
        "n_analytic": week1_results['n_analytic'],
        "confidence_interval": week1_results['confidence_interval'],
        "model_summary": week1_results['model_summary'],
        "estimand": week1_results['estimand'],
        "decision_notes": week1_results['decision_notes']
    },
    {
        "outcome": "week8_kwh", 
        "estimate": week8_results['estimate'],
        "standard_error": week8_results['standard_error'],
        "p_value": week8_results['p_value'],
        "n_analytic": week8_results['n_analytic'],
        "confidence_interval": week8_results['confidence_interval'],
        "model_summary": week8_results['model_summary'],
        "estimand": week8_results['estimand'],
        "decision_notes": week8_results['decision_notes']
    }
]

print(json.dumps(results))