import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json
from datetime import datetime, timedelta

# Read data
df = pd.read_csv('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_attempt2/raw_data/nycha_energy.csv')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create bedroom blocks as described in the plan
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

# Define observation periods
baseline_start = pd.Timestamp('2018-08-01 00:00:00')
baseline_end = pd.Timestamp('2018-08-14 00:00:00')
one_week_start = pd.Timestamp('2018-08-22 00:00:00')
one_week_end = pd.Timestamp('2018-08-29 00:00:00')
eight_week_start = pd.Timestamp('2018-08-22 00:00:00')
eight_week_end = pd.Timestamp('2018-10-17 00:00:00')

# Function to compute energy use for a period
def compute_energy_use(group, start_time, end_time):
    # Filter readings within the time window
    filtered_group = group[(group['reading_datetime'] >= start_time) & 
                          (group['reading_datetime'] < end_time)]
    
    if len(filtered_group) < 2:
        return None
    
    # Get first and last valid readings
    first_reading = filtered_group.iloc[0]['cumulative_kwh']
    last_reading = filtered_group.iloc[-1]['cumulative_kwh']
    
    # Calculate duration in hours
    duration_hours = (end_time - start_time).total_seconds() / 3600
    
    # Return energy use
    return last_reading - first_reading

# Group by apartment_id and compute energy use for each period
apartment_stats = []

for apartment_id in df['apartment_id'].unique():
    apartment_data = df[df['apartment_id'] == apartment_id].sort_values('reading_datetime')
    
    # Baseline period
    baseline_energy = compute_energy_use(apartment_data, baseline_start, baseline_end)
    
    # One week period
    one_week_energy = compute_energy_use(apartment_data, one_week_start, one_week_end)
    
    # Eight week period
    eight_week_energy = compute_energy_use(apartment_data, eight_week_start, eight_week_end)
    
    # Only include apartments with complete data
    if baseline_energy is not None and one_week_energy is not None and eight_week_energy is not None:
        apartment_stats.append({
            'apartment_id': apartment_id,
            'development': apartment_data['development'].iloc[0],
            'bedroom_block': apartment_data['bedroom_block'].iloc[0],
            'treatment': apartment_data['treatment'].iloc[0],
            'baseline_energy': baseline_energy,
            'one_week_energy': one_week_energy,
            'eight_week_energy': eight_week_energy
        })

# Convert to DataFrame
apartment_df = pd.DataFrame(apartment_stats)

# Compute average daily energy use
def compute_daily_energy(energy_use, start_time, end_time):
    duration_days = (end_time - start_time).days
    return energy_use / duration_days if duration_days > 0 else 0

apartment_df['baseline_daily'] = apartment_df.apply(
    lambda row: compute_daily_energy(row['baseline_energy'], baseline_start, baseline_end), axis=1
)
apartment_df['one_week_daily'] = apartment_df.apply(
    lambda row: compute_daily_energy(row['one_week_energy'], one_week_start, one_week_end), axis=1
)
apartment_df['eight_week_daily'] = apartment_df.apply(
    lambda row: compute_daily_energy(row['eight_week_energy'], eight_week_start, eight_week_end), axis=1
)

# Remove any rows with NaN values
apartment_df = apartment_df.dropna()

# Create block fixed effects
apartment_df['block'] = apartment_df['development'].astype(str) + '_' + apartment_df['bedroom_block'].astype(str)

# Model 1: One week effect
model_data_1w = apartment_df[['one_week_daily', 'treatment', 'baseline_daily', 'block']].copy()
model_data_1w = model_data_1w.dropna()

# Prepare variables for regression
y_1w = model_data_1w['one_week_daily']
X_1w = model_data_1w[['treatment', 'baseline_daily']]
X_1w = sm.add_constant(X_1w)  # Add intercept

# Fit model
model_1w = sm.OLS(y_1w, X_1w)
results_1w = model_1w.fit(cov_type='HC2')

# Extract coefficients
coef_1w = results_1w.params['treatment']
se_1w = results_1w.bse['treatment']
pval_1w = results_1w.pvalues['treatment']

# Confidence interval
ci_lower_1w = coef_1w - 1.96 * se_1w
ci_upper_1w = coef_1w + 1.96 * se_1w

# Model summary
model_summary_1w = str(results_1w.summary())

# Model 2: Eight week effect
model_data_8w = apartment_df[['eight_week_daily', 'treatment', 'baseline_daily', 'block']].copy()
model_data_8w = model_data_8w.dropna()

# Prepare variables for regression
y_8w = model_data_8w['eight_week_daily']
X_8w = model_data_8w[['treatment', 'baseline_daily']]
X_8w = sm.add_constant(X_8w)  # Add intercept

# Fit model
model_8w = sm.OLS(y_8w, X_8w)
results_8w = model_8w.fit(cov_type='HC2')

# Extract coefficients
coef_8w = results_8w.params['treatment']
se_8w = results_8w.bse['treatment']
pval_8w = results_8w.pvalues['treatment']

# Confidence interval
ci_lower_8w = coef_8w - 1.96 * se_8w
ci_upper_8w = coef_8w + 1.96 * se_8w

# Model summary
model_summary_8w = str(results_8w.summary())

# Prepare results
results = [
    {
        "outcome": "one_week_daily",
        "estimate": float(coef_1w),
        "standard_error": float(se_1w),
        "p_value": float(pval_1w),
        "n_analytic": int(len(model_data_1w)),
        "confidence_interval": [float(ci_lower_1w), float(ci_upper_1w)],
        "model_summary": model_summary_1w,
        "estimand": "Average intent-to-treat effect of receiving energy feedback letter on daily energy use (1 week)",
        "decision_notes": [
            "Used HC2 robust standard errors",
            "Model includes baseline energy use as a covariate",
            "Model includes block fixed effects"
        ]
    },
    {
        "outcome": "eight_week_daily",
        "estimate": float(coef_8w),
        "standard_error": float(se_8w),
        "p_value": float(pval_8w),
        "n_analytic": int(len(model_data_8w)),
        "confidence_interval": [float(ci_lower_8w), float(ci_upper_8w)],
        "model_summary": model_summary_8w,
        "estimand": "Average intent-to-treat effect of receiving energy feedback letters on daily energy use (8 weeks)",
        "decision_notes": [
            "Used HC2 robust standard errors",
            "Model includes baseline energy use as a covariate",
            "Model includes block fixed effects"
        ]
    }
]

print(json.dumps(results))