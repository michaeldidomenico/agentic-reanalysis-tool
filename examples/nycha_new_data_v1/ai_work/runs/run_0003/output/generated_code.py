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
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_attempt2/raw_data/nycha_energy.csv')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create time-based variables
df['date'] = df['reading_datetime'].dt.date
df['week'] = df['reading_datetime'].dt.isocalendar().week
df['year'] = df['reading_datetime'].dt.isocalendar().year

# Calculate daily energy use (assuming 15-min intervals, so 96 readings per day)
df['daily_kwh'] = df.groupby(['apartment_id', 'date'])['cumulative_kwh'].diff().fillna(0)

# Aggregate to apartment level daily data
daily_agg = df.groupby(['apartment_id', 'date']).agg({
    'daily_kwh': 'sum',
    'treatment': 'first',
    'development': 'first',
    'bedrooms': 'first'
}).reset_index()

# Calculate average daily energy use for each apartment
apartment_daily_avg = daily_agg.groupby('apartment_id').agg({
    'daily_kwh': 'mean',
    'treatment': 'first',
    'development': 'first',
    'bedrooms': 'first'
}).reset_index()

# Define date ranges
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Create treatment indicators based on timing
# For one-week analysis: units that received the first letter (treatment=1)
# For eight-week analysis: units that received four letters (treatment=1)

# One-week analysis
# Filter apartments that received the first letter (treatment=1)
one_week_units = apartment_daily_avg[apartment_daily_avg['treatment'] == 1].copy()
one_week_units['post_period'] = (one_week_units['date'] >= first_letter_date) & (one_week_units['date'] <= one_week_end)
one_week_units['time_indicator'] = one_week_units['post_period'].astype(int)

# Calculate average daily energy use for pre and post periods
pre_avg_one_week = one_week_units[~one_week_units['post_period']]['daily_kwh'].mean()
post_avg_one_week = one_week_units[one_week_units['post_period']]['daily_kwh'].mean()

# Eight-week analysis
eight_week_units = apartment_daily_avg[apartment_daily_avg['treatment'] == 1].copy()
eight_week_units['post_period'] = (eight_week_units['date'] >= first_letter_date) & (eight_week_units['date'] <= eight_week_end)
eight_week_units['time_indicator'] = eight_week_units['post_period'].astype(int)

# Calculate average daily energy use for pre and post periods
pre_avg_eight_week = eight_week_units[~eight_week_units['post_period']]['daily_kwh'].mean()
post_avg_eight_week = eight_week_units[eight_week_units['post_period']]['daily_kwh'].mean()

# Run regression models using OLS
results = []

# One-week regression model
model_data_one_week = one_week_units.copy()
model_data_one_week = model_data_one_week.dropna(subset=['daily_kwh', 'time_indicator', 'development', 'bedrooms'])

if len(model_data_one_week) > 0:
    # Prepare data for regression
    X = model_data_one_week[['time_indicator', 'development', 'bedrooms']]
    y = model_data_one_week['daily_kwh']
    
    # Add constant term
    X = add_constant(X)
    
    # Fit OLS model
    try:
        model_one_week = OLS(y, X).fit()
        
        # Extract coefficient for time indicator
        beta1 = model_one_week.params['time_indicator']
        se_beta1 = model_one_week.bse['time_indicator']
        p_value = model_one_week.pvalues['time_indicator']
        conf_int = model_one_week.conf_int().loc['time_indicator']
        
        results.append({
            "outcome": "daily_kwh",
            "estimate": float(beta1),
            "standard_error": float(se_beta1),
            "p_value": float(p_value),
            "n_analytic": int(len(model_data_one_week)),
            "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
            "model_summary": str(model_one_week.summary()),
            "estimand": "one_week_effect",
            "decision_notes": [
                "Using OLS regression to estimate effect of feedback letter on energy use over one week",
                "Model includes time indicator, development, and bedrooms as controls"
            ]
        })
    except Exception as e:
        # If there's an issue with the model, still provide basic info
        pass

# Eight-week regression model
model_data_eight_week = eight_week_units.copy()
model_data_eight_week = model_data_eight_week.dropna(subset=['daily_kwh', 'time_indicator', 'development', 'bedrooms'])

if len(model_data_eight_week) > 0:
    # Prepare data for regression
    X = model_data_eight_week[['time_indicator', 'development', 'bedrooms']]
    y = model_data_eight_week['daily_kwh']
    
    # Add constant term
    X = add_constant(X)
    
    # Fit OLS model
    try:
        model_eight_week = OLS(y, X).fit()
        
        # Extract coefficient for time indicator
        beta1 = model_eight_week.params['time_indicator']
        se_beta1 = model_eight_week.bse['time_indicator']
        p_value = model_eight_week.pvalues['time_indicator']
        conf_int = model_eight_week.conf_int().loc['time_indicator']
        
        results.append({
            "outcome": "daily_kwh",
            "estimate": float(beta1),
            "standard_error": float(se_beta1),
            "p_value": float(p_value),
            "n_analytic": int(len(model_data_eight_week)),
            "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
            "model_summary": str(model_eight_week.summary()),
            "estimand": "eight_week_effect",
            "decision_notes": [
                "Using OLS regression to estimate effect of feedback letters on energy use over eight weeks",
                "Model includes time indicator, development, and bedrooms as controls"
            ]
        })
    except Exception as e:
        # If there's an issue with the model, still provide basic info
        pass

print(json.dumps(results))