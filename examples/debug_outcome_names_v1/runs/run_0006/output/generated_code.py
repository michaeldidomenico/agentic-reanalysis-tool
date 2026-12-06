import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json
from scipy import stats

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0006/input/raw_data/hud_energy_dfs.csv')

# Define the model formula components
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to run regression and return results
def run_regression(y_col, treatment_col, covariates, data, exclusion_condition=None):
    # Create a working dataframe
    df_working = data.copy()
    
    # Apply exclusion conditions if provided
    if exclusion_condition:
        df_working = df_working[exclusion_condition(df_working)]
    
    # Drop rows with missing values in outcome or treatment
    df_working = df_working.dropna(subset=[y_col, treatment_col] + covariates)
    
    # Prepare variables
    y = df_working[y_col]
    X = df_working[[treatment_col] + covariates]
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC0')
    
    # Extract estimates
    beta_1 = results.params[treatment_col]
    se_beta_1 = results.bse[treatment_col]
    p_value = results.pvalues[treatment_col]
    ci_lower = results.conf_int().loc[treatment_col, 0]
    ci_upper = results.conf_int().loc[treatment_col, 1]
    
    # Model summary string
    model_summary = f"OLS regression with {len(covariates)} covariates"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {len(df_working)} observations",
        f"Covariates included: {', '.join(covariates)}"
    ]
    
    return {
        "outcome": y_col,
        "estimate": float(beta_1),
        "standard_error": float(se_beta_1),
        "p_value": float(p_value),
        "n_analytic": int(len(df_working)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average treatment effect",
        "decision_notes": decision_notes
    }

# For one-week analysis
def exclusion_week1(df):
    # Exclude units with missing data for more than 75% of the outcome period
    # Since we're using valid_week1 flag, we keep those with valid_week1 == 1
    return df['valid_week1'] == 1

# For eight-week analysis
def exclusion_week8(df):
    # Exclude units with missing data for more than 75% of the outcome period
    # Since we're using valid_week8 flag, we keep those with valid_week8 == 1
    return df['valid_week8'] == 1

# Import required modules
import statsmodels.api as sm

# Run analyses
results = []

# One-week analysis
result1 = run_regression(
    y_col='week1_kwh',
    treatment_col='treatment',
    covariates=covariates,
    data=df,
    exclusion_condition=exclusion_week1
)

# Eight-week analysis
result2 = run_regression(
    y_col='week8_kwh',
    treatment_col='treatment',
    covariates=covariates,
    data=df,
    exclusion_condition=exclusion_week8
)

results.append(result1)
results.append(result2)

# Output results as JSON
print(json.dumps(results))