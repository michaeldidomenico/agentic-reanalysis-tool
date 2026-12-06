import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc1
import json

# Read the data
df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_new_data_v1/ai_work/runs/run_0007/input/raw_data/.parquet_cache/nycha_energy.parquet')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create a date column for easier grouping
df['reading_date'] = df['reading_datetime'].dt.date

# Calculate daily energy use by apartment
daily_energy = df.groupby(['apartment_id', 'reading_date'])['cumulative_kwh'].max().reset_index()
daily_energy['daily_kwh'] = daily_energy.groupby('apartment_id')['cumulative_kwh'].diff().fillna(daily_energy['cumulative_kwh'])

# Define the outcome periods
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Filter for relevant period
filtered_daily = daily_energy[
    (daily_energy['reading_date'] >= first_letter_date.date()) & 
    (daily_energy['reading_date'] <= eight_week_end.date())
]

# Aggregate to daily averages per apartment
daily_avg = filtered_daily.groupby(['apartment_id', 'reading_date'])['daily_kwh'].mean().reset_index()

# Calculate weekly averages for each apartment
daily_avg['reading_date'] = pd.to_datetime(daily_avg['reading_date'])
daily_avg['week_number'] = (daily_avg['reading_date'] - pd.Timestamp(first_letter_date)).dt.days // 7

# Get average daily energy use for the one-week and eight-week periods
weekly_avg = daily_avg.groupby(['apartment_id', 'week_number'])['daily_kwh'].mean().reset_index()

# Create a summary table for each apartment
summary = weekly_avg.pivot(index='apartment_id', columns='week_number', values='daily_kwh').reset_index()

# Rename columns for clarity
summary.columns = ['apartment_id', 'week_0', 'week_1', 'week_2', 'week_3', 'week_4', 'week_5', 'week_6', 'week_7']

# Merge with treatment information
treatment_info = df[['apartment_id', 'treatment']].drop_duplicates()
summary = summary.merge(treatment_info, on='apartment_id', how='left')

# Remove apartments with missing treatment info
summary = summary.dropna(subset=['treatment'])

# For one-week analysis, we need to identify those who received personalized letters
# According to the plan, exclude units with missing data for more than 75% of the outcome period
# and units sent non-personalized letters
summary['week_0_missing'] = summary['week_0'].isnull()
summary['week_1_missing'] = summary['week_1'].isnull()

# Exclude units with more than 75% missing data in week 0 (which is the first week after letter)
# This means excluding any unit with missing data for more than 75% of the days in the first week
# Since we're working with daily averages, we'll assume if there's no data for a week, it's missing
summary['missing_ratio_week0'] = summary[['week_0_missing']].mean(axis=1)
one_week_exclude = summary[summary['missing_ratio_week0'] > 0.75]

# Also exclude control units (treatment == 0) for one-week analysis
one_week_exclude_control = summary[summary['treatment'] == 0]

# Combine exclusions for one-week analysis
exclude_one_week = pd.concat([one_week_exclude, one_week_exclude_control]).index

# For eight-week analysis, we consider all weeks up to week 7 (8 weeks total)
# We also exclude units with more than 75% missing data in any of the first 8 weeks
summary['week_0_missing'] = summary['week_0'].isnull()
summary['week_1_missing'] = summary['week_1'].isnull()
summary['week_2_missing'] = summary['week_2'].isnull()
summary['week_3_missing'] = summary['week_3'].isnull()
summary['week_4_missing'] = summary['week_4'].isnull()
summary['week_5_missing'] = summary['week_5'].isnull()
summary['week_6_missing'] = summary['week_6'].isnull()
summary['week_7_missing'] = summary['week_7'].isnull()

# Count missing weeks for each apartment
summary['missing_count'] = summary[['week_0_missing', 'week_1_missing', 'week_2_missing', 'week_3_missing',
                                    'week_4_missing', 'week_5_missing', 'week_6_missing', 'week_7_missing']].sum(axis=1)

# Exclude units with more than 2 missing weeks out of 8 (i.e., more than 25% missing)
eight_week_exclude = summary[summary['missing_count'] > 2]

# Also exclude control units for eight-week analysis
eight_week_exclude_control = summary[summary['treatment'] == 0]

# Combine exclusions for eight-week analysis
exclude_eight_week = pd.concat([eight_week_exclude, eight_week_exclude_control]).index

# Prepare data for modeling
# One-week analysis
summary_one_week = summary.drop(exclude_one_week).copy()
summary_one_week['treatment'] = summary_one_week['treatment'].astype(int)
summary_one_week['y'] = summary_one_week['week_1']  # Average daily energy use in week 1 (after letter)
summary_one_week['intercept'] = 1

# Eight-week analysis
summary_eight_week = summary.drop(exclude_eight_week).copy()
summary_eight_week['treatment'] = summary_eight_week['treatment'].astype(int)
summary_eight_week['y'] = summary_eight_week[['week_1', 'week_2', 'week_3', 'week_4', 'week_5', 'week_6', 'week_7']].mean(axis=1)  # Average of all 8 weeks
summary_eight_week['intercept'] = 1

# Function to run regression and return results
def run_regression(data, y_col, x_col, covariates=None):
    # Drop missing values
    data_clean = data.dropna(subset=[y_col, x_col])
    
    # Add intercept if not present
    if 'intercept' not in data_clean.columns:
        data_clean['intercept'] = 1
    
    # Prepare X matrix
    X_cols = ['intercept', x_col]
    if covariates:
        X_cols.extend(covariates)
    
    X = data_clean[X_cols]
    y = data_clean[y_col]
    
    # Run regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC1')
    
    # Extract estimates
    beta_1 = results.params[x_col]
    se_beta_1 = results.bse[x_col]
    p_value = results.pvalues[x_col]
    conf_int = results.conf_int().loc[x_col]
    
    # Model summary
    model_summary = f"OLS Regression: {y_col} ~ {x_col}"
    if covariates:
        model_summary += f" + {' + '.join(covariates)}"
    
    return {
        "estimate": float(beta_1),
        "standard_error": float(se_beta_1),
        "p_value": float(p_value),
        "n_analytic": int(len(data_clean)),
        "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
        "model_summary": model_summary,
        "estimand": "Average daily energy use change",
        "decision_notes": ["Used HC1 robust standard errors", "Excluded units with missing treatment info"]
    }

# Run regressions
results = []

# One-week analysis
one_week_results = run_regression(summary_one_week, 'y', 'treatment')
one_week_results["outcome"] = "daily_kwh"
one_week_results["estimand"] = "One-week energy reduction"
one_week_results["decision_notes"].extend([
    "Excluded control units for one-week analysis",
    "Excluded units with >75% missing data in first week"
])

results.append(one_week_results)

# Eight-week analysis
eight_week_results = run_regression(summary_eight_week, 'y', 'treatment')
eight_week_results["outcome"] = "daily_kwh"
eight_week_results["estimand"] = "Eight-week energy reduction"
eight_week_results["decision_notes"].extend([
    "Excluded control units for eight-week analysis",
    "Excluded units with >2 missing weeks out of 8"
])

results.append(eight_week_results)

print(json.dumps(results))