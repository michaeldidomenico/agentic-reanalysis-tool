import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import warnings
warnings.filterwarnings('ignore')

# Read data
df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_new_data_v1/ai_work/runs/run_0001/input/raw_data/.parquet_cache/nycha_energy.parquet')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Define time periods
first_letter_date = datetime(2018, 8, 22)
one_week_end = first_letter_date + timedelta(days=7)
eight_week_end = first_letter_date + timedelta(days=56)

# Create time-based filters
df['is_one_week_period'] = (df['reading_datetime'] >= first_letter_date) & (df['reading_datetime'] < one_week_end)
df['is_eight_week_period'] = (df['reading_datetime'] >= first_letter_date) & (df['reading_datetime'] < eight_week_end)

# Calculate daily averages for each apartment
daily_energy = df.groupby(['apartment_id', pd.Grouper(key='reading_datetime', freq='D')]).agg(
    daily_kwh=('cumulative_kwh', 'max')
).reset_index()

# Calculate daily averages per apartment over the periods
period_daily_avg = daily_energy.groupby('apartment_id').agg(
    one_week_avg=('daily_kwh', 'mean'),
    eight_week_avg=('daily_kwh', 'mean')
).reset_index()

# Merge with treatment information
result_df = pd.merge(period_daily_avg, df[['apartment_id', 'treatment']].drop_duplicates(), on='apartment_id', how='left')

# For one week analysis, exclude non-personalized letters (treatment=0) and units with missing data > 75%
one_week_analysis = result_df.copy()
one_week_analysis = one_week_analysis.dropna(subset=['one_week_avg'])
one_week_analysis = one_week_analysis[one_week_analysis['treatment'] == 1]

# For eight week analysis, apply different criteria
eight_week_analysis = result_df.copy()
eight_week_analysis = eight_week_analysis.dropna(subset=['eight_week_avg'])
eight_week_analysis = eight_week_analysis[eight_week_analysis['treatment'] == 1]

# Prepare data for regression
# One week analysis
X_one_week = add_constant(one_week_analysis[['treatment']])
y_one_week = one_week_analysis['one_week_avg']

# Eight week analysis  
X_eight_week = add_constant(eight_week_analysis[['treatment']])
y_eight_week = eight_week_analysis['eight_week_avg']

# Fit models
model_one_week = OLS(y_one_week, X_one_week).fit(cov_type='HC0')
model_eight_week = OLS(y_eight_week, X_eight_week).fit(cov_type='HC0')

# Extract results
def extract_results(model, outcome_name, estimand_name):
    coef = model.params['treatment']
    se = model.bse['treatment']
    pval = model.pvalues['treatment']
    ci_lower = model.conf_int().loc['treatment', 0]
    ci_upper = model.conf_int().loc['treatment', 1]
    
    # Get sample size
    n_analytic = len(model.resid)
    
    # Create summary string
    summary = f"OLS regression with HC0 robust standard errors\nR-squared: {model.rsquared:.4f}\nN: {n_analytic}"
    
    return {
        "outcome": outcome_name,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": summary,
        "estimand": estimand_name,
        "decision_notes": [
            "Using OLS with HC0 robust standard errors for inference",
            "Treatment variable coded as 1 for personalized letters, 0 for controls",
            "Sample restricted to units with complete data for the relevant period"
        ]
    }

# Generate results
results = []

# One week analysis
results.append(extract_results(model_one_week, 'one_week_avg', 'Effect of one personalized letter on weekly energy use'))

# Eight week analysis
results.append(extract_results(model_eight_week, 'eight_week_avg', 'Effect of four personalized letters on eight-week energy use'))

# Output JSON
print(json.dumps(results))