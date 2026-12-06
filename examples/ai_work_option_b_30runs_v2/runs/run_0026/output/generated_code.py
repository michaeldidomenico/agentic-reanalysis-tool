import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0026/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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

# Prepare data for analysis
# For one-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])
df_week1['avg_daily_kwh'] = df_week1['week1_kwh']

# For eight-week analysis
df_week8 = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
df_week8['avg_daily_kwh'] = df_week8['week8_kwh']

# Define block fixed effects (development x bedroom_block)
df_week1['block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare variables for regression
    X = df_subset[['treatment', 'baseline_kwh', 'block']]
    
    # Remove any remaining NaNs
    clean_df = df_subset[['treatment', 'baseline_kwh', 'block']].dropna()
    X_clean = pd.get_dummies(clean_df[['block']], prefix='block', drop_first=True)
    X_clean.insert(0, 'treatment', clean_df['treatment'])
    X_clean.insert(1, 'baseline_kwh', clean_df['baseline_kwh'])
    
    y = df_subset.loc[clean_df.index, outcome_var]
    
    # Run OLS regression
    model = OLS(y, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract results
    coef = results.params['treatment']
    se = results.bse['treatment']
    pval = results.pvalues['treatment']
    
    # Calculate 95% CI
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Number of observations
    n_obs = len(y)
    
    # Model summary
    model_summary = f"OLS Regression Results: {estimand_name}"
    
    # Decision notes
    decision_notes = [
        f"Estimate represents average intent-to-treat effect of receiving energy feedback letter(s)",
        f"Model includes block fixed effects (development x bedroom size group)",
        f"Heteroskedasticity-robust standard errors (HC2) used"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
result_week1 = run_regression(df_week1, 'avg_daily_kwh', 'One-week energy use reduction')
result_week8 = run_regression(df_week8, 'avg_daily_kwh', 'Eight-week energy use reduction')

# Output results as JSON
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))