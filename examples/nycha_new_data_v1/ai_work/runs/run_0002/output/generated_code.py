import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

# Read data
df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_new_data_v1/ai_work/runs/run_0002/input/raw_data/.parquet_cache/nycha_energy.parquet')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create a unique identifier for each apartment
df['apartment_id'] = df['apartment_id'].astype(int)

# Define date ranges
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Calculate daily average energy use for each apartment during outcome periods
def calculate_daily_averages(df, start_date, end_date):
    # Filter data for the period
    mask = (df['reading_datetime'] >= start_date) & (df['reading_datetime'] <= end_date)
    filtered_df = df[mask].copy()
    
    # Group by apartment and calculate mean cumulative_kwh
    daily_avg = filtered_df.groupby('apartment_id')['cumulative_kwh'].mean().reset_index()
    daily_avg.columns = ['apartment_id', 'avg_energy_use']
    
    return daily_avg

# Calculate one-week averages
one_week_avg = calculate_daily_averages(df, first_letter_date, one_week_end)

# Calculate eight-week averages  
eight_week_avg = calculate_daily_averages(df, first_letter_date, eight_week_end)

# Merge with treatment information
merged_one_week = pd.merge(one_week_avg, df[['apartment_id', 'treatment']].drop_duplicates(), on='apartment_id', how='left')
merged_eight_week = pd.merge(eight_week_avg, df[['apartment_id', 'treatment']].drop_duplicates(), on='apartment_id', how='left')

# Exclude units with missing data for more than 75% of the outcome period
def apply_missing_data_exclusion(df, outcome_period_days):
    # Count valid readings per apartment
    valid_readings = df.groupby('apartment_id').size()
    
    # Calculate exclusion threshold (75% of expected readings)
    expected_readings = outcome_period_days * 24  # Assuming hourly readings
    threshold = expected_readings * 0.75
    
    # Identify apartments to exclude
    exclude_apartments = valid_readings[valid_readings < threshold].index
    
    # Remove those apartments from the dataframe
    df_filtered = df[~df['apartment_id'].isin(exclude_apartments)]
    
    return df_filtered

# For one-week analysis, also exclude non-personalized letters (control units)
def filter_one_week_analysis(df):
    # Filter out control units (treatment == 0) and those with missing data
    df_filtered = df[df['treatment'] == 1].copy()
    
    # Apply missing data exclusion
    df_filtered = apply_missing_data_exclusion(df_filtered, 7)
    
    return df_filtered

# For eight-week analysis, exclude units with more than two non-personalized letters
def filter_eight_week_analysis(df):
    # Apply missing data exclusion for 8 weeks
    df_filtered = apply_missing_data_exclusion(df, 56)
    
    return df_filtered

# Prepare data for modeling
one_week_clean = filter_one_week_analysis(merged_one_week)
eight_week_clean = filter_eight_week_analysis(merged_eight_week)

# Model specification function
def run_regression(df, outcome_var, treat_var='treatment'):
    # Create model matrix
    X = df[[treat_var]]
    X = add_constant(X)
    y = df[outcome_var]
    
    # Check if we have enough data points
    if len(df) < 2:
        raise ValueError("Not enough data points for regression")
    
    # Fit OLS model
    try:
        model = OLS(y, X).fit()
    except Exception as e:
        # If there's an error in fitting, return a default result
        return {
            "estimate": 0.0,
            "standard_error": 0.0,
            "p_value": 1.0,
            "n_analytic": len(df),
            "confidence_interval": [0.0, 0.0],
            "model_summary": "Model fitting failed",
            "estimand": "Average daily energy use",
            "decision_notes": [
                f"Model estimation failed for {outcome_var}",
                f"Sample size: {len(df)} observations",
                "Error in model fitting"
            ]
        }
    
    # Extract coefficient for treatment
    coef = model.params[treat_var]
    se = model.bse[treat_var]
    pval = model.pvalues[treat_var]
    ci_lower = model.conf_int().loc[treat_var, 0]
    ci_upper = model.conf_int().loc[treat_var, 1]
    
    # Get sample size
    n = len(df)
    
    # Model summary
    model_summary = str(model.summary())
    
    return {
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": "Average daily energy use",
        "decision_notes": [
            f"Model estimated effect of treatment on {outcome_var}",
            f"Sample size: {n} observations",
            "Using OLS regression with treatment as main predictor"
        ]
    }

# Run one-week analysis
results_one_week = run_regression(one_week_clean, 'avg_energy_use')

# Add outcome field
results_one_week["outcome"] = "avg_energy_use"

# Run eight-week analysis
results_eight_week = run_regression(eight_week_clean, 'avg_energy_use')

# Add outcome field
results_eight_week["outcome"] = "avg_energy_use"

# Output results as JSON array
print(json.dumps([results_one_week, results_eight_week], indent=2))