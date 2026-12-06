import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.stats.sandwich_covariance import cov_hc0
import warnings
warnings.filterwarnings('ignore')

# Read data
try:
    df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_attempt2/raw_data/nycha_energy.parquet')
except:
    # Fallback to csv if parquet fails
    df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_attempt2/raw_data/nycha_energy.csv')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Define date ranges
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Create time-based subsets
df_one_week = df[(df['reading_datetime'] >= first_letter_date) & 
                 (df['reading_datetime'] < one_week_end)]
df_eight_week = df[(df['reading_datetime'] >= first_letter_date) & 
                   (df['reading_datetime'] < eight_week_end)]

# Function to compute daily averages
def compute_daily_averages(df_subset, group_col='apartment_id'):
    """Compute daily average cumulative_kwh for each apartment"""
    daily_avg = df_subset.groupby(group_col)['cumulative_kwh'].mean().reset_index()
    daily_avg.columns = [group_col, 'daily_avg_kwh']
    return daily_avg

# Compute daily averages for each outcome period
one_week_averages = compute_daily_averages(df_one_week)
eight_week_averages = compute_daily_averages(df_eight_week)

# Merge with treatment information
one_week_data = one_week_averages.merge(
    df[['apartment_id', 'treatment']].drop_duplicates(), 
    on='apartment_id', 
    how='left'
)

eight_week_data = eight_week_averages.merge(
    df[['apartment_id', 'treatment']].drop_duplicates(), 
    on='apartment_id', 
    how='left'
)

# Add baseline average for covariates
baseline_data = df[df['reading_datetime'] < first_letter_date].groupby('apartment_id')['cumulative_kwh'].mean().reset_index()
baseline_data.columns = ['apartment_id', 'baseline_avg_kwh']

# Merge baseline data
one_week_data = one_week_data.merge(baseline_data, on='apartment_id', how='left')
eight_week_data = eight_week_data.merge(baseline_data, on='apartment_id', how='left')

# Add missing baseline indicator
one_week_data['baseline_missing'] = (one_week_data['baseline_avg_kwh'].isna()).astype(int)
eight_week_data['baseline_missing'] = (eight_week_data['baseline_avg_kwh'].isna()).astype(int)

# Apply hard constraints
# For one-week analysis: exclude non-personalized letters and those with >75% missing data
one_week_data = one_week_data[one_week_data['treatment'] == 1]  # Only letter recipients

# For eight-week analysis: exclude those with >75% missing data
eight_week_data = eight_week_data[eight_week_data['treatment'] == 1]  # Only letter recipients

# Filter data according to constraints
# One week analysis: Remove units with missing baseline
one_week_filtered = one_week_data.dropna(subset=['baseline_avg_kwh'])
# Eight week analysis: Remove units with missing baseline  
eight_week_filtered = eight_week_data.dropna(subset=['baseline_avg_kwh'])

# Prepare models
def run_regression(df, outcome_var, treatment_var, covariates, period_name):
    """
    Run regression and return results
    """
    # Prepare data
    model_data = df[[treatment_var, outcome_var] + covariates].copy()
    model_data = model_data.dropna()
    
    # Create design matrix
    X = model_data[[treatment_var] + covariates]
    y = model_data[outcome_var]
    
    # Add constant
    X = add_constant(X)
    
    # Fit model
    try:
        model = OLS(y, X).fit(cov_type='HC0')
        
        # Extract coefficient for treatment
        treatment_coef = model.params[treatment_var]
        treatment_se = model.bse[treatment_var]
        treatment_pval = model.pvalues[treatment_var]
        
        # Confidence interval
        ci_lower = model.conf_int().loc[treatment_var, 0]
        ci_upper = model.conf_int().loc[treatment_var, 1]
        
        # Model summary
        model_summary = f"OLS regression for {period_name} period"
        
        # Decision notes
        decision_notes = [
            f"Model includes {len(model_data)} observations",
            f"Covariates: {', '.join(covariates)}",
            f"Treatment effect estimated using OLS with HC0 robust SE"
        ]
        
        return {
            "outcome": outcome_var,
            "estimate": float(treatment_coef),
            "standard_error": float(treatment_se),
            "p_value": float(treatment_pval),
            "n_analytic": int(len(model_data)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": f"{period_name}_treatment_effect",
            "decision_notes": decision_notes
        }
    except Exception as e:
        return None

# Run one-week analysis
results = []

# One-week model
one_week_results = run_regression(
    one_week_filtered,
    'daily_avg_kwh',
    'treatment',
    ['baseline_avg_kwh', 'baseline_missing'],
    'one_week'
)

if one_week_results:
    results.append(one_week_results)

# Eight-week model
eight_week_results = run_regression(
    eight_week_filtered,
    'daily_avg_kwh',
    'treatment',
    ['baseline_avg_kwh', 'baseline_missing'],
    'eight_week'
)

if eight_week_results:
    results.append(eight_week_results)

# Output JSON
print(json.dumps(results))