import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_final/runs/run_0002/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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

# Calculate average daily energy use for one week and eight week periods
# For one week: week1_kwh / 7
# For eight week: week8_kwh / 56
df['avg_daily_week1'] = df['week1_kwh'] / 7
df['avg_daily_week8'] = df['week8_kwh'] / 56

# Create block fixed effects variables (development * bedroom_block)
df['dev_bedroom_interaction'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Remove rows with missing outcome variables
df_clean_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
df_clean_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])

# Define function to run regression and return results
def run_regression(df, outcome_var, estimand_name):
    # Prepare variables
    y = df[outcome_var]
    X = df[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(df['dev_bedroom_interaction'], prefix='block')
    X = pd.concat([X, block_dummies], axis=1)
    
    # Drop rows with missing values in model variables
    model_data = pd.concat([y, X], axis=1).dropna()
    y_model = model_data[y.name]
    X_model = model_data[X.columns]
    
    # Run regression
    model = OLS(y_model, X_model)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef_name = 'treatment'
    if coef_name not in results.params.index:
        return None
    
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    n_analytic = len(model_data)
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = f"OLS Regression Results: {estimand_name}"
    
    # Decision notes
    decision_notes = [
        f"Model includes treatment indicator and baseline energy use",
        f"Block fixed effects included: development x bedroom group interactions",
        f"Heteroskedasticity-robust standard errors (HC2) used"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions for both outcomes
result_week1 = run_regression(df_clean_week1, 'avg_daily_week1', 'Average daily energy use reduction in one week')
result_week8 = run_regression(df_clean_week8, 'avg_daily_week8', 'Average daily energy use reduction in eight weeks')

# Output results as JSON array
results = [r for r in [result_week1, result_week8] if r is not None]
print(json.dumps(results))