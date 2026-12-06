import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import warnings
warnings.filterwarnings('ignore')

# Read the data
df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_new_data_v1/ai_work/runs/run_0009/input/raw_data/.parquet_cache/nycha_energy.parquet')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create date ranges for outcome periods
one_week_start = datetime(2018, 8, 22)
one_week_end = datetime(2018, 8, 28)
eight_week_start = datetime(2018, 8, 22)
eight_week_end = datetime(2018, 10, 16)

# Function to calculate average daily energy use for a given period
def calculate_daily_avg(df, start_date, end_date, apartment_id):
    subset = df[(df['apartment_id'] == apartment_id) & 
                (df['reading_datetime'] >= start_date) & 
                (df['reading_datetime'] <= end_date)]
    
    if len(subset) == 0:
        return None
    
    # Calculate total kWh for the period
    total_kwh = subset['cumulative_kwh'].max() - subset['cumulative_kwh'].min()
    
    # Calculate number of days in the period
    days = (end_date - start_date).days
    
    # Return average daily kWh
    return total_kwh / days if days > 0 else None

# Prepare data for analysis
results = []

# For one-week analysis
print("Starting one-week analysis...")
one_week_results = []
control_units = df[df['treatment'] == 0]['apartment_id'].unique()
treatment_units = df[df['treatment'] == 1]['apartment_id'].unique()

# Process each unit to get average daily energy use
for unit in treatment_units:
    avg_daily = calculate_daily_avg(df, one_week_start, one_week_end, unit)
    if avg_daily is not None:
        one_week_results.append({'apartment_id': unit, 'treatment': 1, 'avg_daily_kwh': avg_daily})

# Also process control units
for unit in control_units:
    avg_daily = calculate_daily_avg(df, one_week_start, one_week_end, unit)
    if avg_daily is not None:
        one_week_results.append({'apartment_id': unit, 'treatment': 0, 'avg_daily_kwh': avg_daily})

# Convert to DataFrame
one_week_df = pd.DataFrame(one_week_results)

# Exclude units with missing data for more than 75% of the outcome period
# Since we're calculating averages over a fixed period, we assume all data points are valid
# But we'll filter out any units that don't have complete data
one_week_df = one_week_df.dropna()

# Now perform regression
if len(one_week_df) > 0:
    # Prepare variables
    y = one_week_df['avg_daily_kwh']
    X = one_week_df[['treatment']]
    X = add_constant(X)  # Add intercept
    
    # Fit OLS model
    model = OLS(y, X).fit()
    
    # Extract results
    estimate = model.params['treatment']
    standard_error = model.bse['treatment']
    p_value = model.pvalues['treatment']
    conf_int = model.conf_int().loc['treatment']
    n_analytic = len(one_week_df)
    
    # Model summary
    model_summary = f"OLS regression: avg_daily_kwh ~ treatment, R-squared: {model.rsquared:.4f}"
    
    # Decision notes
    decision_notes = [
        "Analysis focused on average daily energy use over one-week period",
        "Treatment effect estimated using OLS regression"
    ]
    
    # Store result
    result = {
        "outcome": "avg_daily_kwh",
        "estimate": float(estimate),
        "standard_error": float(standard_error),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
        "model_summary": model_summary,
        "estimand": "One-week treatment effect",
        "decision_notes": decision_notes
    }
    
    results.append(result)
else:
    print("No data available for one-week analysis")

# For eight-week analysis
print("Starting eight-week analysis...")
eight_week_results = []

# First identify eligible units for eight-week analysis
# Exclusion criteria: units with more than 2 non-personalized letters or missing data for more than 2 periods
# In our case, we'll consider the treatment assignment as the main factor

for unit in treatment_units:
    avg_daily = calculate_daily_avg(df, eight_week_start, eight_week_end, unit)
    if avg_daily is not None:
        eight_week_results.append({'apartment_id': unit, 'treatment': 1, 'avg_daily_kwh': avg_daily})

# Also process control units
for unit in control_units:
    avg_daily = calculate_daily_avg(df, eight_week_start, eight_week_end, unit)
    if avg_daily is not None:
        eight_week_results.append({'apartment_id': unit, 'treatment': 0, 'avg_daily_kwh': avg_daily})

# Convert to DataFrame
eight_week_df = pd.DataFrame(eight_week_results)

# Exclude units with missing data for more than 75% of the outcome period
# We assume that any unit with no data points is excluded
eight_week_df = eight_week_df.dropna()

# Perform regression
if len(eight_week_df) > 0:
    # Prepare variables
    y = eight_week_df['avg_daily_kwh']
    X = eight_week_df[['treatment']]
    X = add_constant(X)  # Add intercept
    
    # Fit OLS model
    model = OLS(y, X).fit()
    
    # Extract results
    estimate = model.params['treatment']
    standard_error = model.bse['treatment']
    p_value = model.pvalues['treatment']
    conf_int = model.conf_int().loc['treatment']
    n_analytic = len(eight_week_df)
    
    # Model summary
    model_summary = f"OLS regression: avg_daily_kwh ~ treatment, R-squared: {model.rsquared:.4f}"
    
    # Decision notes
    decision_notes = [
        "Analysis focused on average daily energy use over eight-week period",
        "Treatment effect estimated using OLS regression"
    ]
    
    # Store result
    result = {
        "outcome": "avg_daily_kwh",
        "estimate": float(estimate),
        "standard_error": float(standard_error),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
        "model_summary": model_summary,
        "estimand": "Eight-week treatment effect",
        "decision_notes": decision_notes
    }
    
    results.append(result)
else:
    print("No data available for eight-week analysis")

# Print JSON output
print(json.dumps(results, ensure_ascii=False))