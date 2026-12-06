import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import statsmodels.api as sm
import json
from scipy import stats

# Read data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_attempt2/raw_data/nycha_energy.csv')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create bedroom blocks as per plan
def create_bedroom_blocks(bedrooms):
    if bedrooms in ['EF', '02', '03']:
        return 1  # efficiency, studio, 1 bedroom
    elif bedrooms == '04':
        return 2  # 2 bedroom
    elif bedrooms == '05':
        return 3  # 3 bedroom
    elif bedrooms in ['06', '07']:
        return 4  # 4, 5 bedroom
    else:
        return None

df['bedroom_block'] = df['bedrooms'].apply(create_bedroom_blocks)

# Create baseline and outcome periods
# Baseline: August 1 - August 14 (00:00 to 00:00 on August 15)
baseline_start = pd.Timestamp('2018-08-01 00:00:00')
baseline_end = pd.Timestamp('2018-08-15 00:00:00')

# One week: August 22 - August 28 (00:00 to 00:00 on August 29)
one_week_start = pd.Timestamp('2018-08-22 00:00:00')
one_week_end = pd.Timestamp('2018-08-29 00:00:00')

# Eight week: August 22 - October 16 (00:00 to 00:00 on October 17)
eight_week_start = pd.Timestamp('2018-08-22 00:00:00')
eight_week_end = pd.Timestamp('2018-10-17 00:00:00')

# Function to compute energy use over a period
def compute_energy_use(df, start_time, end_time, apartment_id_col='apartment_id'):
    # Filter for the time period
    mask = (df['reading_datetime'] >= start_time) & (df['reading_datetime'] < end_time)
    filtered_df = df[mask].copy()
    
    # Group by apartment_id and get first and last readings
    grouped = filtered_df.groupby(apartment_id_col)
    
    # Get first valid reading
    first_readings = grouped.apply(lambda x: x.sort_values('reading_datetime').iloc[0])
    first_readings = first_readings[['reading_datetime', 'cumulative_kwh']].rename(columns={'cumulative_kwh': 'first_kwh'})
    
    # Get last valid reading
    last_readings = grouped.apply(lambda x: x.sort_values('reading_datetime').iloc[-1])
    last_readings = last_readings[['reading_datetime', 'cumulative_kwh']].rename(columns={'cumulative_kwh': 'last_kwh'})
    
    # Merge to get both
    energy_df = pd.merge(first_readings, last_readings, left_index=True, right_index=True)
    
    # Calculate energy use
    energy_df['energy_use'] = energy_df['last_kwh'] - energy_df['first_kwh']
    
    # Calculate duration in hours
    energy_df['duration_hours'] = (energy_df['reading_datetime_y'] - energy_df['reading_datetime_x']).dt.total_seconds() / 3600
    
    # Calculate average daily energy use (convert to days)
    days_in_period = (end_time - start_time).total_seconds() / (24 * 3600)
    energy_df['avg_daily_energy_use'] = energy_df['energy_use'] / days_in_period
    
    return energy_df

# Compute baseline energy use
baseline_energy = compute_energy_use(df, baseline_start, baseline_end)

# Compute one-week energy use
one_week_energy = compute_energy_use(df, one_week_start, one_week_end)

# Compute eight-week energy use
eight_week_energy = compute_energy_use(df, eight_week_start, eight_week_end)

# Merge all data together
merged_df = pd.merge(baseline_energy[['avg_daily_energy_use']], 
                     one_week_energy[['avg_daily_energy_use']], 
                     left_index=True, right_index=True, suffixes=('_baseline', '_one_week'))

merged_df = pd.merge(merged_df, 
                     eight_week_energy[['avg_daily_energy_use']], 
                     left_index=True, right_index=True, suffixes=('', '_eight_week'))

# Add treatment indicator
merged_df = pd.merge(merged_df, 
                     df[['apartment_id', 'treatment']].drop_duplicates(), 
                     left_index=True, right_on='apartment_id', how='left')

# Add bedroom block
merged_df = pd.merge(merged_df, 
                     df[['apartment_id', 'bedroom_block']].drop_duplicates(), 
                     left_index=True, right_on='apartment_id', how='left')

# Add development
merged_df = pd.merge(merged_df, 
                     df[['apartment_id', 'development']].drop_duplicates(), 
                     left_index=True, right_on='apartment_id', how='left')

# Drop any rows with missing data in key variables
merged_df = merged_df.dropna(subset=['avg_daily_energy_use_baseline', 'avg_daily_energy_use_one_week', 
                                     'avg_daily_energy_use_eight_week', 'treatment', 'bedroom_block', 'development'])

# Create block variable (development by bedroom_block)
merged_df['block'] = merged_df['development'].astype(str) + '_' + merged_df['bedroom_block'].astype(str)

# Prepare data for regression
# For one week analysis
data_one_week = merged_df[['avg_daily_energy_use_baseline', 'avg_daily_energy_use_one_week', 'treatment', 'block']].copy()
data_one_week.columns = ['baseline_energy', 'energy_use', 'treatment', 'block']

# For eight week analysis
data_eight_week = merged_df[['avg_daily_energy_use_baseline', 'avg_daily_energy_use_eight_week', 'treatment', 'block']].copy()
data_eight_week.columns = ['baseline_energy', 'energy_use', 'treatment', 'block']

# Function to run regression and return results
def run_regression(data, outcome_var, estimand_name):
    # Prepare data for modeling
    data = data.copy()
    data['intercept'] = 1
    
    # Create dummy variables for blocks
    block_dummies = pd.get_dummies(data['block'], prefix='block')
    
    # Combine with original data
    X = pd.concat([data[['intercept', 'treatment', 'baseline_energy']], block_dummies], axis=1)
    y = data[outcome_var]
    
    # Remove any rows with NaN in outcome or predictors
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[outcome_var]
    X_clean = clean_data[X.columns]
    
    # Fit OLS model
    model = sm.OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    beta1 = results.params['treatment']
    se_beta1 = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Number of observations
    n_analytic = len(y_clean)
    
    # Model summary
    model_summary = f"OLS regression with {len(block_dummies.columns)} block dummies"
    
    # Decision notes
    decision_notes = []
    if n_analytic < 100:
        decision_notes.append("Small sample size detected")
    
    return {
        "outcome": outcome_var,
        "estimate": float(beta1),
        "standard_error": float(se_beta1),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
results = []

# One week analysis
result_one_week = run_regression(data_one_week, 'energy_use', 'Average daily energy use reduction in one week')
results.append(result_one_week)

# Eight week analysis
result_eight_week = run_regression(data_eight_week, 'energy_use', 'Average daily energy use reduction in eight weeks')
results.append(result_eight_week)

# Print JSON output
print(json.dumps(results, indent=2))