import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs/runs/run_0002/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(data_path)

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Prepare data for analysis
# For one-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])
df_week1['avg_daily_kwh_week1'] = df_week1['week1_kwh'] / 7  # Average daily energy use

# For eight-week analysis
df_week8 = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
df_week8['avg_daily_kwh_week8'] = df_week8['week8_kwh'] / 56  # Average daily energy use

# Define function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Create block indicators
    df_subset = df_subset.copy()
    df_subset['development_block'] = df_subset['development'].astype(str) + '_' + df_subset['bedroom_block'].astype(str)
    
    # Prepare model matrix
    X = pd.DataFrame({
        'treatment': df_subset['treatment'],
        'baseline_kwh': df_subset['baseline_kwh']
    })
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(df_subset['development_block'], prefix='block')
    X = pd.concat([X, block_dummies], axis=1)
    
    y = df_subset[outcome_var]
    
    # Remove any rows with NaN in model variables
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y.name]
    X_clean = clean_data[X.columns]
    
    # Run OLS regression
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    if coef_name not in results.params.index:
        # Check what coefficients are actually available
        available_coeffs = list(results.params.index)
        raise ValueError(f"Coefficient {coef_name} not found in model. Available coefficients: {available_coeffs}")
    
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    conf_int = results.conf_int()[coef_name]
    
    # Create model summary
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}. Treatment effect: {coef_name}"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {len(clean_data)}",
        f"Estimand: {estimand_name}",
        "Model includes block fixed effects (development x bedroom block)",
        "Covariate: baseline_kwh"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(clean_data)),
        "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions for both outcomes
results = []

# One-week analysis
try:
    week1_result = run_regression(df_week1, 'avg_daily_kwh_week1', 'Average daily energy use reduction in one week')
    results.append(week1_result)
except Exception as e:
    print(f"Error in one-week analysis: {e}")

# Eight-week analysis
try:
    week8_result = run_regression(df_week8, 'avg_daily_kwh_week8', 'Average daily energy use reduction in eight weeks')
    results.append(week8_result)
except Exception as e:
    print(f"Error in eight-week analysis: {e}")

# Print results as JSON
print(json.dumps(results, indent=2))