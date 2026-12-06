import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_5runs_v2/runs/run_0005/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(data_path)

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

# Create block fixed effects variables
df['dev_bedroom'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define outcome variables and their corresponding analysis periods
outcomes = [
    {
        'name': 'week1_kwh',
        'period': 'one_week'
    },
    {
        'name': 'week8_kwh',
        'period': 'eight_week'
    }
]

results = []

for outcome in outcomes:
    outcome_var = outcome['name']
    
    # Prepare data for analysis
    # Exclude units with missing outcome data
    subset_df = df.dropna(subset=[outcome_var])
    
    # Create the model matrix
    X = pd.DataFrame({
        'treatment': subset_df['treatment'],
        'baseline_kwh': subset_df['baseline_kwh'],
        'missing_baseline': subset_df['baseline_kwh'].isna().astype(int)
    })
    
    # Add block fixed effects
    X['dev_bedroom'] = subset_df['dev_bedroom']
    
    # Convert to dummy variables
    X = pd.get_dummies(X, columns=['dev_bedroom'], drop_first=True)
    
    # Ensure all required variables exist
    if 'missing_baseline' not in X.columns:
        X['missing_baseline'] = 0
    
    # Drop any remaining NaN values in X
    X = X.dropna()
    
    # Align y with X
    y = subset_df.loc[X.index, outcome_var]
    
    # Fit the model
    model = OLS(y, X)
    fitted_model = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    if coef_name in fitted_model.params.index:
        estimate = fitted_model.params[coef_name]
        std_err = fitted_model.bse[coef_name]
        p_value = fitted_model.pvalues[coef_name]
        
        # Calculate 95% CI
        ci_lower = fitted_model.conf_int().loc[coef_name, 0]
        ci_upper = fitted_model.conf_int().loc[coef_name, 1]
        
        # Count observations
        n_obs = len(y)
        
        # Model summary string
        model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}"
        
        # Determine estimand
        if outcome['period'] == 'one_week':
            estimand = 'Average ITT effect on one-week energy use'
        else:
            estimand = 'Average ITT effect on eight-week energy use'
            
        # Decision notes
        decision_notes = [
            f"Using {outcome_var} as outcome variable",
            f"Sample size: {n_obs}",
            "Model includes treatment indicator, baseline kWh, missing baseline indicator, and block fixed effects"
        ]
        
        # Append result
        results.append({
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_obs),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand,
            "decision_notes": decision_notes
        })

# Output results
print(json.dumps(results))