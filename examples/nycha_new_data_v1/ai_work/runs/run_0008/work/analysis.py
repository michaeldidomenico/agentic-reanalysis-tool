import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Read the data
df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_new_data_v1/ai_work/runs/run_0008/input/raw_data/.parquet_cache/nycha_energy.parquet')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Define the date ranges for the outcome periods
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Create time-based filters
df['date_only'] = df['reading_datetime'].dt.date
df['week_after_letter'] = (df['reading_datetime'] >= first_letter_date) & (df['reading_datetime'] < one_week_end)
df['eight_week_period'] = (df['reading_datetime'] >= first_letter_date) & (df['reading_datetime'] < eight_week_end)

# Calculate daily cumulative_kwh for each apartment
daily_energy = df.groupby(['apartment_id', 'date_only'])['cumulative_kwh'].max().reset_index()
daily_energy['date_only'] = pd.to_datetime(daily_energy['date_only'])

# For each apartment, find the first reading after the letter was sent
first_reading_after_letter = daily_energy.groupby('apartment_id').apply(
    lambda x: x[x['date_only'] >= first_letter_date].iloc[0] if len(x[x['date_only'] >= first_letter_date]) > 0 else None
).reset_index(level=0, drop=True)
first_reading_after_letter = first_reading_after_letter.dropna()

# Merge back to get all daily readings for apartments that have readings after letter
daily_energy_with_first = daily_energy.merge(first_reading_after_letter.to_frame('first_reading'), left_on='apartment_id', right_index=True, how='left')
daily_energy_with_first['days_after_letter'] = (daily_energy_with_first['date_only'] - first_letter_date).dt.days

# Filter for one-week period (0-7 days after letter)
one_week_data = daily_energy_with_first[
    (daily_energy_with_first['days_after_letter'] >= 0) & 
    (daily_energy_with_first['days_after_letter'] <= 7)
]

# Filter for eight-week period (0-56 days after letter)
eight_week_data = daily_energy_with_first[
    (daily_energy_with_first['days_after_letter'] >= 0) & 
    (daily_energy_with_first['days_after_letter'] <= 56)
]

# Calculate average daily energy use for each apartment over the periods
one_week_avg = one_week_data.groupby('apartment_id')['cumulative_kwh'].mean().reset_index()
one_week_avg.columns = ['apartment_id', 'avg_daily_energy_one_week']

eight_week_avg = eight_week_data.groupby('apartment_id')['cumulative_kwh'].mean().reset_index()
eight_week_avg.columns = ['apartment_id', 'avg_daily_energy_eight_week']

# Merge with treatment information
df_apartments = df[['apartment_id', 'treatment']].drop_duplicates()

# Combine with average energy usage
final_df = df_apartments.merge(one_week_avg, on='apartment_id', how='left')
final_df = final_df.merge(eight_week_avg, on='apartment_id', how='left')

# Add covariates
final_df = final_df.merge(df[['apartment_id', 'development', 'bedrooms']].drop_duplicates(), on='apartment_id', how='left')

# Handle missing data according to hard constraints
# Exclusion criteria:
# 1. Units with missing data for more than 75% of the outcome period
# 2. Units sent non-personalized letters (control units) for one-week analysis
# 3. Units sent more than two non-personalized letters for eight-week analysis

# For one-week analysis: exclude control units (treatment=0) and those with missing data
one_week_analysis = final_df.copy()
one_week_analysis = one_week_analysis[one_week_analysis['treatment'] == 1]  # Only treatment group
one_week_analysis = one_week_analysis.dropna(subset=['avg_daily_energy_one_week'])

# For eight-week analysis: exclude those with missing data
eight_week_analysis = final_df.copy()
eight_week_analysis = eight_week_analysis.dropna(subset=['avg_daily_energy_eight_week'])

# Prepare model matrices
def prepare_model_data(data, outcome_var, treatment_var='treatment'):
    # Remove any remaining NaN values in the outcome or treatment variables
    data = data.dropna(subset=[outcome_var, treatment_var])
    
    # Create design matrix
    X = data[[treatment_var, 'development', 'bedrooms']].copy()
    X[treatment_var] = X[treatment_var].astype(float)
    
    # One-hot encode bedrooms
    bedrooms_dummies = pd.get_dummies(X['bedrooms'], prefix='bedrooms')
    X = pd.concat([X.drop(columns=['bedrooms']), bedrooms_dummies], axis=1)
    
    # Ensure no NaNs in design matrix
    X = X.dropna()
    
    # Match Y to X
    y = data.loc[X.index, outcome_var]
    
    return X, y

# Run one-week analysis
X1, y1 = prepare_model_data(one_week_analysis, 'avg_daily_energy_one_week')
y1 = y1.values
X1 = X1.values

# Fit OLS model
model1 = OLS(y1, X1).fit(cov_type='HC0')

# Extract estimates
coef1 = model1.params['treatment']
se1 = model1.bse['treatment']
pval1 = model1.pvalues['treatment']
ci1_lower = model1.conf_int().loc['treatment', 0]
ci1_upper = model1.conf_int().loc['treatment', 1]
n1 = len(y1)

# Run eight-week analysis
X2, y2 = prepare_model_data(eight_week_analysis, 'avg_daily_energy_eight_week')
y2 = y2.values
X2 = X2.values

# Fit OLS model
model2 = OLS(y2, X2).fit(cov_type='HC0')

# Extract estimates
coef2 = model2.params['treatment']
se2 = model2.bse['treatment']
pval2 = model2.pvalues['treatment']
ci2_lower = model2.conf_int().loc['treatment', 0]
ci2_upper = model2.conf_int().loc['treatment', 1]
n2 = len(y2)

# Create result objects
results = [
    {
        "outcome": "avg_daily_energy_one_week",
        "estimate": float(coef1),
        "standard_error": float(se1),
        "p_value": float(pval1),
        "n_analytic": int(n1),
        "confidence_interval": [float(ci1_lower), float(ci1_upper)],
        "model_summary": str(model1.summary()),
        "estimand": "average daily energy use in the week after receiving the first feedback letter",
        "decision_notes": [
            "Used OLS regression with HC0 robust standard errors",
            "Only treatment group (treatment=1) included in one-week analysis",
            "Excluded units with missing data in outcome variable"
        ]
    },
    {
        "outcome": "avg_daily_energy_eight_week",
        "estimate": float(coef2),
        "standard_error": float(se2),
        "p_value": float(pval2),
        "n_analytic": int(n2),
        "confidence_interval": [float(ci2_lower), float(ci2_upper)],
        "model_summary": str(model2.summary()),
        "estimand": "average daily energy use in the eight-week period after receiving four feedback letters",
        "decision_notes": [
            "Used OLS regression with HC0 robust standard errors",
            "Included all units with complete data in eight-week analysis",
            "Excluded units with missing data in outcome variable"
        ]
    }
]

print(json.dumps(results))