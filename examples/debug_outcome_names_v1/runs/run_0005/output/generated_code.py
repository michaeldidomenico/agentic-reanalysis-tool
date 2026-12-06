import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json
from scipy import stats

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0005/input/raw_data/hud_energy_dfs.csv')

# Define the model formula components
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to compute robust standard errors
def get_robust_se(model_results):
    # Get the covariance matrix
    cov_matrix = cov_hc0(model_results)
    # Extract standard errors
    se = np.sqrt(np.diag(cov_matrix))
    return se

# Function to run regression and return results
def run_regression(df_subset, outcome_var, treatment_var, covariates, estimand_name):
    # Prepare data
    vars_to_use = [outcome_var, treatment_var] + covariates
    clean_df = df_subset.dropna(subset=vars_to_use)
    
    # Create the model formula
    y = clean_df[outcome_var]
    X = clean_df[[treatment_var] + covariates]
    X = sm.add_constant(X)  # Add intercept
    
    # Fit the model
    model = OLS(y, X)
    results = model.fit(cov_type='HC0')
    
    # Extract estimates
    estimate = results.params[treatment_var]
    se = results.bse[treatment_var]
    p_value = results.pvalues[treatment_var]
    
    # Confidence interval
    ci_lower = results.conf_int().loc[treatment_var, 0]
    ci_upper = results.conf_int().loc[treatment_var, 1]
    
    # Model summary
    model_summary = f"OLS Regression Results: {estimand_name}"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {len(clean_df)}",
        f"Covariates included: {', '.join(covariates)}",
        f"Model uses robust standard errors (HC0)"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(len(clean_df)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run analyses
import statsmodels.api as sm

# Analysis 1: One-week outcome
# Exclusion criteria: units with missing data for more than 75% of the outcome period
# This means we need to filter out units with missing week1_kwh values
valid_week1_df = df[df['valid_week1'] == 1]
one_week_analysis = run_regression(
    valid_week1_df,
    'week1_kwh',
    'treatment',
    covariates,
    'One-week energy use reduction'
)

# Analysis 2: Eight-week outcome
# Exclusion criteria: units with missing data for more than 75% of the outcome period
# For 8-week analysis, we also need to ensure that valid_week8 is 1
valid_week8_df = df[df['valid_week8'] == 1]
eight_week_analysis = run_regression(
    valid_week8_df,
    'week8_kwh',
    'treatment',
    covariates,
    'Eight-week energy use reduction'
)

# Output results as JSON
results = [one_week_analysis, eight_week_analysis]
print(json.dumps(results, indent=2))