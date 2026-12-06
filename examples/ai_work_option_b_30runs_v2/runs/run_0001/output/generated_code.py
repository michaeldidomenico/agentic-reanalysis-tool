import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0001/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(data_path)

# Create bedroom blocks as specified
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5+ bedrooms
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the model specification function
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare variables
    y = df_subset[outcome_var]
    treatment = df_subset['treatment']
    baseline = df_subset['baseline_kwh']
    # Create block dummies (excluding first for reference)
    blocks = pd.get_dummies(df_subset['block'], prefix='block', drop_first=True)
    
    # Combine regressors
    X = pd.concat([treatment, baseline, blocks], axis=1)
    
    # Drop any rows with missing values in key variables
    clean_data = pd.concat([y, treatment, baseline, blocks], axis=1).dropna()
    
    # Reindex to ensure alignment
    y_clean = clean_data[y.name]
    X_clean = clean_data.drop(columns=[y.name])
    
    # Run regression
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef = results.params['treatment']
    se = results.bse['treatment']
    pval = results.pvalues['treatment']
    
    # Calculate 95% CI
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Model summary
    model_summary = f"OLS with HC2 standard errors, {len(clean_data)} observations"
    
    # Decision notes
    decision_notes = [
        f"Estimand: {estimand_name}",
        "Model includes treatment indicator, baseline energy use, and block fixed effects",
        "Standard errors are heteroskedasticity-robust (HC2)"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(len(clean_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run primary analyses
results = []

# One week outcome
results.append(run_regression(df, 'week1_kwh', 'Average daily energy use reduction in one week'))

# Eight week outcome  
results.append(run_regression(df, 'week8_kwh', 'Average daily energy use reduction in eight weeks'))

print(json.dumps(results))