import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0023/input/raw_data/hud_energy.xlsx')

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

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For the one-week analysis
# Filter for valid week1 data (non-missing)
df_week1 = df[df['valid_week1'] == 1].copy()

# Calculate average daily energy use for one week
# The week1_kwh is already total energy use for the week
# We need to divide by 7 to get average daily energy use
df_week1['avg_daily_energy_week1'] = df_week1['week1_kwh'] / 7

# For the eight-week analysis
# Filter for valid week8 data (non-missing)
df_week8 = df[df['valid_week8'] == 1].copy()

# Calculate average daily energy use for eight weeks
# The week8_kwh is already total energy use for the 8 weeks
# We need to divide by 56 to get average daily energy use
df_week8['avg_daily_energy_week8'] = df_week8['week8_kwh'] / 56

# Prepare data for modeling
# One week analysis
model_data_week1 = df_week1[['avg_daily_energy_week1', 'treatment', 'baseline_kwh', 'block']].dropna()
model_data_week1['intercept'] = 1

# Eight week analysis
model_data_week8 = df_week8[['avg_daily_energy_week8', 'treatment', 'baseline_kwh', 'block']].dropna()
model_data_week8['intercept'] = 1

# Define function to run regression and compute results
def run_regression(data, outcome_var, treatment_var, covariates, block_vars):
    # Prepare the model matrix
    y = data[outcome_var]
    
    # Create design matrix X with intercept
    X_cols = [treatment_var] + covariates
    X = data[X_cols]
    X['intercept'] = 1
    
    # Add block dummies (excluding first to avoid collinearity)
    for block in block_vars:
        dummies = pd.get_dummies(data[block], prefix=block, drop_first=True)
        X = pd.concat([X, dummies], axis=1)
    
    # Run OLS regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = results.params[coef_name]
    se = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    n_analytic = len(results.resid)
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc[coef_name, 0]
    ci_upper = results.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. N={n_analytic}"
    
    # Decision notes
    decision_notes = [
        f"Coefficient for {coef_name}: {estimate:.4f}",
        f"Standard Error: {se:.4f}",
        f"P-value: {p_value:.4f}",
        f"95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(estimate),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average ITT effect of receiving feedback letter on {outcome_var}",
        "decision_notes": decision_notes
    }

# Run regressions
result_week1 = run_regression(
    model_data_week1,
    'avg_daily_energy_week1',
    'treatment',
    ['baseline_kwh'],
    ['block']
)

result_week8 = run_regression(
    model_data_week8,
    'avg_daily_energy_week8',
    'treatment',
    ['baseline_kwh'],
    ['block']
)

# Output results
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))