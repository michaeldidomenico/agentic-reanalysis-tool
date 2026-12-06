import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json
from scipy import stats

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0003/input/raw_data/hud_energy_dfs.csv')

# Define the model formula components
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to compute regression results
def run_regression(data, outcome_var, treatment_var='treatment'):
    # Prepare data
    vars_to_use = [outcome_var, treatment_var] + covariates
    clean_data = data[vars_to_use].dropna()
    
    # Create design matrix
    X = clean_data[covariates + [treatment_var]]
    X = pd.get_dummies(X, columns=[treatment_var], drop_first=True)
    y = clean_data[outcome_var]
    
    # Fit model
    model = OLS(y, X)
    results = model.fit(cov_type='HC0')
    
    # Extract coefficient of interest
    treatment_coef = results.params[treatment_var]
    treatment_se = results.bse[treatment_var]
    treatment_pval = results.pvalues[treatment_var]
    
    # Confidence interval
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    return {
        'estimate': treatment_coef,
        'standard_error': treatment_se,
        'p_value': treatment_pval,
        'n_analytic': len(clean_data),
        'confidence_interval': [ci_lower, ci_upper],
        'model_summary': str(results.summary()),
        'outcome': outcome_var,
        'estimand': f'Difference in {outcome_var} between treatment and control'
    }

# Run analyses for one-week outcome
one_week_results = run_regression(df, 'week1_kwh')

# Run analyses for eight-week outcome
eight_week_results = run_regression(df, 'week8_kwh')

# Add decision notes
one_week_results['decision_notes'] = [
    "Used OLS with HC0 robust standard errors",
    "Included covariates: development, bedrooms, sqft, occupants, baseline_kwh",
    "Excluded observations with missing data in any model variable"
]

eight_week_results['decision_notes'] = [
    "Used OLS with HC0 robust standard errors",
    "Included covariates: development, bedrooms, sqft, occupants, baseline_kwh",
    "Excluded observations with missing data in any model variable"
]

# Output JSON array
results = [one_week_results, eight_week_results]
print(json.dumps(results, indent=2))