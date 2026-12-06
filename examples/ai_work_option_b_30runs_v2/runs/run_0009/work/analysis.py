import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0009/input/raw_data/hud_energy.xlsx')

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
df_week1 = df_week1[df_week1['valid_week1'] == 1]  # Only valid week 1 data

# For eight-week analysis
df_week8 = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
df_week8 = df_week8[df_week8['valid_week8'] == 1]  # Only valid week 8 data

# Function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Create block indicators (development x bedroom block)
    df_subset['dev_block'] = df_subset['development'].astype(str) + '_' + df_subset['bedroom_block'].astype(str)
    
    # Create dummy variables for block fixed effects
    block_dummies = pd.get_dummies(df_subset['dev_block'], prefix='block')
    
    # Prepare model matrix
    X = pd.DataFrame({
        'treatment': df_subset['treatment'],
        'baseline_kwh': df_subset['baseline_kwh']
    })
    
    # Add block dummies (excluding one for reference)
    X = pd.concat([X, block_dummies.iloc[:, :-1]], axis=1)
    
    # Remove any remaining NaNs
    clean_data = pd.concat([X, df_subset[outcome_var]], axis=1).dropna()
    y = clean_data[outcome_var]
    X_clean = clean_data[X.columns]
    
    # Fit OLS model
    model = OLS(y, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = results.params['treatment']
    treatment_se = results.bse['treatment']
    treatment_pvalue = results.pvalues['treatment']
    
    # Calculate 95% CI
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors. N={len(y)}"
    
    # Decision notes
    decision_notes = [
        f"Model includes treatment indicator, baseline kWh, and block fixed effects",
        f"Block fixed effects: {len(block_dummies.columns)} categories"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pvalue),
        "n_analytic": int(len(y)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run analyses
results = []

# One-week analysis
result_week1 = run_regression(df_week1, 'week1_kwh', 'Average daily energy use reduction in one week')
results.append(result_week1)

# Eight-week analysis
result_week8 = run_regression(df_week8, 'week8_kwh', 'Average daily energy use reduction in eight weeks')
results.append(result_week8)

# Print results as JSON
print(json.dumps(results, indent=2))