import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0004/input/raw_data/hud_energy_dfs.csv')

# Define the model formula
def run_regression(df_subset, outcome_var, treatment_var='treatment'):
    # Prepare data
    model_vars = [outcome_var, treatment_var, 'development', 'bedrooms', 'sqft', 'occupants']
    
    # Drop rows with any missing values in model variables
    model_df = df_subset[model_vars].dropna()
    
    # Create design matrix
    X = model_df[['development', 'bedrooms', 'sqft', 'occupants']]
    X = sm.add_constant(X)  # Add intercept
    y = model_df[outcome_var]
    treatment = model_df[treatment_var]
    
    # Run regression
    model = sm.OLS(y, X.join(treatment)).fit()
    
    # Extract coefficient of interest
    coef = model.params[treatment_var]
    se = model.bse[treatment_var]
    p_value = model.pvalues[treatment_var]
    
    # Confidence interval
    ci_lower, ci_upper = model.conf_int().loc[treatment_var]
    
    return {
        'estimate': coef,
        'standard_error': se,
        'p_value': p_value,
        'n_analytic': len(model_df),
        'confidence_interval': [ci_lower, ci_upper],
        'model_summary': str(model.summary()),
        'estimand': f'Difference in {outcome_var} between treatment and control',
        'decision_notes': [
            f"Model includes controls: development, bedrooms, sqft, occupants",
            f"Sample size: {len(model_df)} observations"
        ]
    }

# Analysis 1: One week effect
# Exclude units with missing data for more than 75% of the outcome period
# For week1_kwh, we need to check if valid_week1 is 1
df_week1 = df[df['valid_week1'] == 1].copy()

# Check missing rate for week1_kwh
missing_rate_week1 = df_week1['week1_kwh'].isna().sum() / len(df_week1)

# Excluded if missing > 75%
if missing_rate_week1 > 0.75:
    df_week1 = df_week1.dropna(subset=['week1_kwh'])

# Run regression for week1
result_week1 = run_regression(df_week1, 'week1_kwh')

# Analysis 2: Eight week effect
# Exclude units with missing data for more than 75% of the outcome period
# For week8_kwh, we need to check if valid_week8 is 1
df_week8 = df[df['valid_week8'] == 1].copy()

# Check missing rate for week8_kwh
missing_rate_week8 = df_week8['week8_kwh'].isna().sum() / len(df_week8)

# Excluded if missing > 75%
if missing_rate_week8 > 0.75:
    df_week8 = df_week8.dropna(subset=['week8_kwh'])

# Run regression for week8
result_week8 = run_regression(df_week8, 'week8_kwh')

# Output results as JSON array
results = [result_week1, result_week8]
print(json.dumps(results))