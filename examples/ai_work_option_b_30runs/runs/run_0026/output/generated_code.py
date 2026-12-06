import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0026/input/raw_data/hud_energy.xlsx')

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

# Define the two primary outcomes
outcomes = {
    'week1_kwh': {
        'description': 'Average daily energy use during one week after expected receipt of the first letter',
        'start_date': '2018-08-22',
        'end_date': '2018-08-29'
    },
    'week8_kwh': {
        'description': 'Average daily energy use during eight weeks after expected receipt of the first letter',
        'start_date': '2018-08-22',
        'end_date': '2018-10-17'
    }
}

# Function to compute regression results
def run_regression(df_subset, outcome_var, treatment_var='treatment'):
    # Drop rows with missing outcome or treatment variables
    subset = df_subset.dropna(subset=[outcome_var, treatment_var])
    
    # Create model matrix
    X = subset[[treatment_var, 'baseline_kwh']]
    X = sm.add_constant(X)  # Add intercept
    
    y = subset[outcome_var]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    conf_int = results.conf_int().loc[coef_name]
    
    return {
        'estimate': estimate,
        'standard_error': std_err,
        'p_value': p_value,
        'n_analytic': len(subset),
        'confidence_interval': [conf_int[0], conf_int[1]],
        'model_summary': str(results.summary()),
        'estimand': f'Average intent-to-treat effect of receiving energy feedback letter on {outcome_var}',
        'decision_notes': [
            f"Sample size: {len(subset)} units",
            "Model includes baseline energy use as covariate",
            "Robust standard errors (HC2) used"
        ]
    }

# Run regressions for both outcomes
import statsmodels.api as sm

results = []

# One week outcome
result_week1 = run_regression(df, 'week1_kwh')
result_week1['outcome'] = 'week1_kwh'
results.append(result_week1)

# Eight week outcome
result_week8 = run_regression(df, 'week8_kwh')
result_week8['outcome'] = 'week8_kwh'
results.append(result_week8)

# Print JSON output
print(json.dumps(results, indent=2))