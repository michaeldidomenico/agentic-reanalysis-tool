import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0030/input/raw_data/hud_energy.xlsx')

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

# Define function to compute regression results
def run_regression(y_col, outcome_name, df_subset):
    # Prepare data
    y = df_subset[y_col]
    X = df_subset[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(df_subset['development'].astype(str) + '_' + df_subset['bedroom_block'].astype(str), drop_first=True)
    X = pd.concat([X, block_dummies], axis=1)
    
    # Remove rows with missing values in any of the variables
    clean_data = pd.concat([y, X], axis=1).dropna()
    
    y_clean = clean_data[y_col]
    X_clean = clean_data.drop(columns=[y_col])
    
    # Run regression
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. N={len(clean_data)}"
    
    # Estimand
    estimand = f"Average ITT effect on {outcome_name}"
    
    # Decision notes
    decision_notes = [
        f"Using {outcome_name} as outcome variable",
        f"Model includes treatment indicator, baseline kWh, and block fixed effects",
        f"Standard errors are heteroskedasticity-robust (HC2)"
    ]
    
    return {
        "outcome": y_col,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(len(clean_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": decision_notes
    }

# Run primary analyses
results = []

# One-week outcome analysis
one_week_results = run_regression('week1_kwh', 'average daily energy use (one week)', df)
results.append(one_week_results)

# Eight-week outcome analysis  
eight_week_results = run_regression('week8_kwh', 'average daily energy use (eight weeks)', df)
results.append(eight_week_results)

print(json.dumps(results))