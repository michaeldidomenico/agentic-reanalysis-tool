import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Read the data
df = pd.read_parquet('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/nycha_new_data_v3/ai_work/runs/run_0002/input/raw_data/.parquet_cache/nycha_energy.parquet')

# Convert reading_datetime to datetime
df['reading_datetime'] = pd.to_datetime(df['reading_datetime'])

# Create bedroom blocks as per the plan
def create_bedroom_blocks(bedrooms):
    if bedrooms in ['EF', '02', '03']:
        return 1  # efficiency; studio; 1 bedroom
    elif bedrooms == '04':
        return 2  # 2 bedroom
    elif bedrooms == '05':
        return 3  # 3 bedroom
    elif bedrooms in ['06', '07']:
        return 4  # 4 bedroom; 5 bedroom
    else:
        return None

df['bedroom_block'] = df['bedrooms'].apply(create_bedroom_blocks)

# Define observation periods
baseline_start = datetime(2018, 8, 1, 0, 0)
baseline_end = datetime(2018, 8, 15, 0, 0)
one_week_start = datetime(2018, 8, 22, 0, 0)
one_week_end = datetime(2018, 8, 29, 0, 0)
eight_week_start = datetime(2018, 8, 22, 0, 0)
eight_week_end = datetime(2018, 10, 17, 0, 0)

# Function to compute energy use for a period
def compute_energy_use(group, start_time, end_time):
    # Filter for the period
    mask = (group['reading_datetime'] >= start_time) & (group['reading_datetime'] < end_time)
    period_data = group[mask].copy()
    
    if len(period_data) == 0:
        return None
    
    # Sort by time
    period_data = period_data.sort_values('reading_datetime')
    
    # Get first and last valid readings
    first_reading = period_data.iloc[0]
    last_reading = period_data.iloc[-1]
    
    # Calculate energy use
    energy_use = last_reading['cumulative_kwh'] - first_reading['cumulative_kwh']
    time_span = (last_reading['reading_datetime'] - first_reading['reading_datetime']).total_seconds() / 3600  # hours
    
    # If time span is 0, return None
    if time_span <= 0:
        return None
        
    return energy_use, time_span

# Group by apartment_id and compute energy use
results = []

# Process one week outcome
print("Processing one week outcome...")
one_week_results = []
for apartment_id in df['apartment_id'].unique():
    apartment_data = df[df['apartment_id'] == apartment_id].copy()
    
    # Compute energy use for baseline
    baseline_energy, baseline_hours = compute_energy_use(apartment_data, baseline_start, baseline_end)
    
    # Compute energy use for one week
    one_week_energy, one_week_hours = compute_energy_use(apartment_data, one_week_start, one_week_end)
    
    if baseline_energy is not None and one_week_energy is not None:
        # Calculate average daily energy use
        avg_daily_baseline = baseline_energy / (baseline_hours / 24)
        avg_daily_one_week = one_week_energy / (one_week_hours / 24)
        
        # Store results
        one_week_results.append({
            'apartment_id': apartment_id,
            'development': apartment_data['development'].iloc[0],
            'bedroom_block': apartment_data['bedroom_block'].iloc[0],
            'treatment': apartment_data['treatment'].iloc[0],
            'baseline_energy': avg_daily_baseline,
            'one_week_energy': avg_daily_one_week
        })

one_week_df = pd.DataFrame(one_week_results)

# Process eight week outcome
print("Processing eight week outcome...")
eight_week_results = []
for apartment_id in df['apartment_id'].unique():
    apartment_data = df[df['apartment_id'] == apartment_id].copy()
    
    # Compute energy use for baseline
    baseline_energy, baseline_hours = compute_energy_use(apartment_data, baseline_start, baseline_end)
    
    # Compute energy use for eight weeks
    eight_week_energy, eight_week_hours = compute_energy_use(apartment_data, eight_week_start, eight_week_end)
    
    if baseline_energy is not None and eight_week_energy is not None:
        # Calculate average daily energy use
        avg_daily_baseline = baseline_energy / (baseline_hours / 24)
        avg_daily_eight_week = eight_week_energy / (eight_week_hours / 24)
        
        # Store results
        eight_week_results.append({
            'apartment_id': apartment_id,
            'development': apartment_data['development'].iloc[0],
            'bedroom_block': apartment_data['bedroom_block'].iloc[0],
            'treatment': apartment_data['treatment'].iloc[0],
            'baseline_energy': avg_daily_baseline,
            'eight_week_energy': avg_daily_eight_week
        })

eight_week_df = pd.DataFrame(eight_week_results)

# Remove rows with missing values
one_week_clean = one_week_df.dropna()
eight_week_clean = eight_week_df.dropna()

# Perform regression analysis for one week
print("Performing regression analysis for one week...")
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2

# Prepare data for one week model
X_one_week = pd.DataFrame({
    'treatment': one_week_clean['treatment'],
    'baseline_energy': one_week_clean['baseline_energy']
})

# Add block fixed effects
block_vars = pd.get_dummies(one_week_clean[['development', 'bedroom_block']], prefix=['dev', 'bed'])
X_one_week = pd.concat([X_one_week, block_vars], axis=1)

# Add intercept
X_one_week.insert(0, 'intercept', 1)

y_one_week = one_week_clean['one_week_energy']

# Fit OLS model
model_one_week = OLS(y_one_week, X_one_week).fit(cov_type='HC2')

# Extract coefficient for treatment
beta1_estimate = model_one_week.params['treatment']
se_beta1 = model_one_week.bse['treatment']
p_value = model_one_week.pvalues['treatment']
ci_lower = model_one_week.conf_int().loc['treatment', 0]
ci_upper = model_one_week.conf_int().loc['treatment', 1]

# Store results for one week
result_one_week = {
    "outcome": "one_week_energy",
    "estimate": beta1_estimate,
    "standard_error": se_beta1,
    "p_value": p_value,
    "n_analytic": len(one_week_clean),
    "confidence_interval": [ci_lower, ci_upper],
    "model_summary": str(model_one_week.summary()),
    "estimand": "Average intent-to-treat effect of receiving energy feedback letter on average daily energy use (one week)",
    "decision_notes": [
        "Used OLS regression with HC2 standard errors",
        "Included block fixed effects (development x bedroom block)",
        "Controlled for baseline energy use"
    ]
}

# Perform regression analysis for eight week
print("Performing regression analysis for eight week...")
# Prepare data for eight week model
X_eight_week = pd.DataFrame({
    'treatment': eight_week_clean['treatment'],
    'baseline_energy': eight_week_clean['baseline_energy']
})

# Add block fixed effects
block_vars = pd.get_dummies(eight_week_clean[['development', 'bedroom_block']], prefix=['dev', 'bed'])
X_eight_week = pd.concat([X_eight_week, block_vars], axis=1)

# Add intercept
X_eight_week.insert(0, 'intercept', 1)

y_eight_week = eight_week_clean['eight_week_energy']

# Fit OLS model
model_eight_week = OLS(y_eight_week, X_eight_week).fit(cov_type='HC2')

# Extract coefficient for treatment
beta1_estimate_eight = model_eight_week.params['treatment']
se_beta1_eight = model_eight_week.bse['treatment']
p_value_eight = model_eight_week.pvalues['treatment']
ci_lower_eight = model_eight_week.conf_int().loc['treatment', 0]
ci_upper_eight = model_eight_week.conf_int().loc['treatment', 1]

# Store results for eight week
result_eight_week = {
    "outcome": "eight_week_energy",
    "estimate": beta1_estimate_eight,
    "standard_error": se_beta1_eight,
    "p_value": p_value_eight,
    "n_analytic": len(eight_week_clean),
    "confidence_interval": [ci_lower_eight, ci_upper_eight],
    "model_summary": str(model_eight_week.summary()),
    "estimand": "Average intent-to-treat effect of receiving energy feedback letters on average daily energy use (eight week)",
    "decision_notes": [
        "Used OLS regression with HC2 standard errors",
        "Included block fixed effects (development x bedroom block)",
        "Controlled for baseline energy use"
    ]
}

# Output results
import json
results_array = [result_one_week, result_eight_week]
print(json.dumps(results_array))