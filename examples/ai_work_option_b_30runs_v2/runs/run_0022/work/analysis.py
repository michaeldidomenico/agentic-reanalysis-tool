import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0022/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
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
    return kwh_column / 7.0  # Assuming 7-day period for weekly data

# Prepare data for one-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'baseline_kwh', 'treatment'])
df_week1['avg_daily_energy'] = compute_avg_daily_energy(df_week1['week1_kwh'], df_week1['valid_week1'])

# Prepare data for eight-week analysis  
df_week8 = df.dropna(subset=['week8_kwh', 'baseline_kwh', 'treatment'])
df_week8['avg_daily_energy'] = compute_avg_daily_energy(df_week8['week8_kwh'], df_week8['valid_week8'])

# Define function to run regression and return results
def run_regression(data, outcome_col, estimand_name):
    # Create block fixed effects
    blocks = pd.get_dummies(data['block'], prefix='block')
    
    # Prepare X matrix
    X = pd.concat([
        pd.DataFrame({'treatment': data['treatment']}),
        pd.DataFrame({'baseline_kwh': data['baseline_kwh']}),
        blocks
    ], axis=1)
    
    # Drop any remaining NaNs in X
    X = X.dropna()
    y = data.loc[X.index, outcome_col]
    
    # Run regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Model summary
    model_summary = f"OLS with HC2 standard errors, {len(X)} observations"
    
    # Decision notes
    decision_notes = [
        f"Estimand: {estimand_name}",
        "Model includes treatment indicator, baseline kWh, and block fixed effects",
        "Standard errors are heteroskedasticity-robust (HC2)"
    ]
    
    return {
        "outcome": outcome_col,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(len(X)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run analyses
results = []

# One-week analysis
result_week1 = run_regression(df_week1, 'avg_daily_energy', 'Average daily energy use reduction in one week')
results.append(result_week1)

# Eight-week analysis
result_week8 = run_regression(df_week8, 'avg_daily_energy', 'Average daily energy use reduction in eight weeks')
results.append(result_week8)

# Print results as JSON
print(json.dumps(results, indent=2))