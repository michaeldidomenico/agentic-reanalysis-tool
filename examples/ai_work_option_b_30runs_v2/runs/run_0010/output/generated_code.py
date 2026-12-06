import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0010/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # Efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:  # 2 bedroom
        return 2
    elif row['bedrooms'] == 4:  # 3 bedroom
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to compute average daily energy use
def compute_avg_daily_energy(kwh_column, valid_column):
    # Convert to daily averages
    return kwh_column / 7.0  # Assuming 7 days for weekly periods

# Process one-week outcome
df['avg_daily_week1'] = compute_avg_daily_energy(df['week1_kwh'], df['valid_week1'])

# Process eight-week outcome
df['avg_daily_week8'] = compute_avg_daily_energy(df['week8_kwh'], df['valid_week8'])

# Create indicators for missing baseline
df['missing_baseline'] = (df['baseline_kwh'].isna()).astype(int)

# Prepare data for modeling
# For one-week analysis
week1_data = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
week1_data['baseline_scaled'] = (week1_data['baseline_kwh'] - week1_data['baseline_kwh'].mean()) / week1_data['baseline_kwh'].std()

# For eight-week analysis
week8_data = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])
week8_data['baseline_scaled'] = (week8_data['baseline_kwh'] - week8_data['baseline_kwh'].mean()) / week8_data['baseline_kwh'].std()

# Function to run regression and return results
def run_regression(data, outcome_col, estimand_name):
    # Create dummy variables for blocks
    blocks = pd.get_dummies(data['block'], prefix='block')
    
    # Combine predictors
    X = pd.concat([
        data[['treatment', 'baseline_scaled']], 
        blocks
    ], axis=1)
    
    # Add intercept
    X['intercept'] = 1
    
    y = data[outcome_col]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = f"OLS with HC2 standard errors. N={len(data)}, R-squared={results.rsquared:.4f}"
    
    # Decision notes
    decision_notes = [
        f"Estimate represents average intent-to-treat effect on {outcome_col}",
        "Model includes block fixed effects and baseline energy use as covariate"
    ]
    
    return {
        "outcome": outcome_col,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
week1_result = run_regression(week1_data, 'avg_daily_week1', 'Average daily energy use (one week)')
week8_result = run_regression(week8_data, 'avg_daily_week8', 'Average daily energy use (eight weeks)')

# Output results as JSON array
results = [week1_result, week8_result]
print(json.dumps(results, indent=2))