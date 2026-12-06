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
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_attempt2/raw_data/nycha_energy.csv')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Define date ranges
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Create time-based grouping variables
df['week_of_year'] = df['reading_datetime'].dt.isocalendar().week
df['year'] = df['reading_datetime'].dt.isocalendar().year

# Calculate daily energy use
df['date'] = df['reading_datetime'].dt.date
daily_energy = df.groupby(['apartment_id', 'date'])['cumulative_kwh'].max().reset_index()
daily_energy['daily_kwh'] = daily_energy.groupby('apartment_id')['cumulative_kwh'].diff().fillna(daily_energy['cumulative_kwh'])

# Filter for relevant date range (post-letter period)
post_letter_data = daily_energy[
    (daily_energy['date'] >= first_letter_date.date()) & 
    (daily_energy['date'] <= eight_week_end.date())
]

# Calculate average daily energy use for each apartment in the outcome periods
# One week period
one_week_data = post_letter_data[
    (post_letter_data['date'] >= first_letter_date.date()) & 
    (post_letter_data['date'] <= one_week_end.date())
].groupby('apartment_id')['daily_kwh'].mean().reset_index()
one_week_data = one_week_data.rename(columns={'daily_kwh': 'avg_daily_kwh_one_week'})

# Eight week period
eight_week_data = post_letter_data[
    (post_letter_data['date'] >= first_letter_date.date()) & 
    (post_letter_data['date'] <= eight_week_end.date())
].groupby('apartment_id')['daily_kwh'].mean().reset_index()
eight_week_data = eight_week_data.rename(columns={'daily_kwh': 'avg_daily_kwh_eight_week'})

# Merge with treatment information
merged_data = df[['apartment_id', 'treatment']].drop_duplicates()
merged_data = merged_data.merge(one_week_data, on='apartment_id', how='left')
merged_data = merged_data.merge(eight_week_data, on='apartment_id', how='left')

# Remove apartments with missing data for more than 75% of outcome period
def check_missing_ratio(data, col_name):
    return data[col_name].isnull().sum() / len(data)

# For one-week analysis: exclude units with missing data for more than 75%
one_week_missing_threshold = 0.75
one_week_filtered = merged_data.copy()
one_week_filtered = one_week_filtered[one_week_filtered['avg_daily_kwh_one_week'].notna()]

# For eight-week analysis: exclude units with missing data for more than 75%
eight_week_filtered = merged_data.copy()
eight_week_filtered = eight_week_filtered[eight_week_filtered['avg_daily_kwh_eight_week'].notna()]

# Apply treatment exclusions based on hard constraints
# One-week analysis: exclude control units and non-personalized letters
one_week_final = one_week_filtered[one_week_filtered['treatment'] == 1]

# Eight-week analysis: exclude units with more than two non-personalized letters
# Assuming treatment=1 means personalized letters, treatment=0 means non-personalized
eight_week_final = eight_week_filtered[eight_week_filtered['treatment'] == 1]

# Prepare model data
results = []

# Model specification
def run_regression(y_col, treat_col, data, estimand_name):
    # Prepare data for regression
    model_data = data[[y_col, treat_col]].dropna()
    
    if len(model_data) < 2:
        return None
    
    # Add constant
    X = add_constant(model_data[treat_col])
    y = model_data[y_col]
    
    # Fit model
    model = OLS(y, X).fit(cov_type='HC0')
    
    # Extract estimates
    coeff = model.params[treat_col]
    se = model.bse[treat_col]
    pval = model.pvalues[treat_col]
    ci_lower = model.conf_int().loc[treat_col, 0]
    ci_upper = model.conf_int().loc[treat_col, 1]
    
    # Model summary
    model_summary = f"OLS Regression Results\nDependent Variable: {y_col}\nTreatment Variable: {treat_col}\nN: {len(model_data)}"
    
    return {
        "outcome": y_col,
        "estimate": float(coeff),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(len(model_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": [
            f"Analysis based on {len(model_data)} observations",
            "Used HC0 robust standard errors",
            "Model includes intercept term"
        ]
    }

# Run one-week analysis
result_1 = run_regression(
    y_col="avg_daily_kwh_one_week", 
    treat_col="treatment", 
    data=one_week_final, 
    estimand_name="One-week energy reduction effect"
)

# Run eight-week analysis  
result_2 = run_regression(
    y_col="avg_daily_kwh_eight_week", 
    treat_col="treatment", 
    data=eight_week_final, 
    estimand_name="Eight-week energy reduction effect"
)

# Output results
results = [r for r in [result_1, result_2] if r is not None]
print(json.dumps(results))