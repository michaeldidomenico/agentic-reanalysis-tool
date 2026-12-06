import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0001/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom or higher
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Prepare for analysis - handle missing data according to plan
# For one-week outcome: exclude units with missing week1_kwh
# For eight-week outcome: exclude units with missing week8_kwh

# One-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'baseline_kwh', 'treatment'])

# Eight-week analysis  
df_week8 = df.dropna(subset=['week8_kwh', 'baseline_kwh', 'treatment'])

# Function to run regression and return results
def run_regression(df_subset, outcome_var, estimand_name):
    # Create block fixed effects
    dummies = pd.get_dummies(df_subset['block'], drop_first=True)
    
    # Prepare X matrix
    X = pd.concat([dummies, df_subset[['baseline_kwh', 'treatment']]], axis=1)
    
    # Add constant term
    X['const'] = 1
    
    # Prepare y vector
    y = df_subset[outcome_var]
    
    # Run OLS
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    try:
        estimate = results.params['treatment']
        se = results.bse['treatment']
        p_value = results.pvalues['treatment']
        
        # Calculate 95% CI
        ci_lower = estimate - 1.96 * se
        ci_upper = estimate + 1.96 * se
        
        # Model summary string
        model_summary = f"OLS with HC2 standard errors. N={len(df_subset)}"
        
        # Decision notes
        decision_notes = [
            f"Model includes {len(dummies.columns)} block fixed effects",
            f"Estimand: {estimand_name}",
            "No multiple comparison adjustments applied"
        ]
        
        return {
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(se),
            "p_value": float(p_value),
            "n_analytic": int(len(df_subset)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand_name,
            "decision_notes": decision_notes
        }
    except KeyError:
        # If treatment not found in params, return None
        return None

# Run both analyses
results = []

# One-week outcome
result_week1 = run_regression(df_week1, 'week1_kwh', 'Average daily energy use reduction in one week')
if result_week1:
    results.append(result_week1)

# Eight-week outcome  
result_week8 = run_regression(df_week8, 'week8_kwh', 'Average daily energy use reduction in eight weeks')
if result_week8:
    results.append(result_week8)

# Print results as JSON array
print(json.dumps(results, indent=2))