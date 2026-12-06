import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
file_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0020/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(file_path)

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    bedrooms = row['bedrooms']
    if bedrooms in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif bedrooms == 3:  # 2 bedroom
        return 2
    elif bedrooms == 4:  # 3 bedroom
        return 3
    elif bedrooms >= 5:  # 4 bedroom, 5 bedroom
        return 4
    else:
        return None

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define the two primary outcomes
outcome_periods = {
    'week1_kwh': {
        'start_date': '2018-08-22',
        'end_date': '2018-08-29'
    },
    'week8_kwh': {
        'start_date': '2018-08-22',
        'end_date': '2018-10-17'
    }
}

# Function to compute average daily energy use
def compute_avg_daily_energy(df, outcome_col):
    # For now, we'll assume the outcome columns already contain average daily kWh
    # If needed, we can adjust this function to calculate it from raw data
    return df[outcome_col]

# Initialize results list
results = []

# Process each outcome
for outcome_var in ['week1_kwh', 'week8_kwh']:
    
    # Prepare data for regression
    subset_df = df.dropna(subset=[outcome_var, 'treatment', 'baseline_kwh', 'bedroom_block', 'development'])
    
    # Create block fixed effects variables
    subset_df['dev_block'] = subset_df['development'].astype(str) + '_' + subset_df['bedroom_block'].astype(str)
    
    # Add intercept
    subset_df['intercept'] = 1
    
    # Prepare regressors
    X_vars = ['treatment', 'baseline_kwh']
    
    # Create dummy variables for dev_block
    dummies = pd.get_dummies(subset_df['dev_block'], prefix='dev_block')
    
    # Combine X variables
    X = subset_df[X_vars].copy()
    X = pd.concat([X, dummies], axis=1)
    
    # Ensure treatment is binary (0 or 1)
    X['treatment'] = X['treatment'].astype(int)
    
    # Prepare outcome variable
    y = subset_df[outcome_var]
    
    # Drop any remaining rows with missing values in X or y
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[outcome_var]
    X_clean = clean_data[X_vars + list(dummies.columns)]
    
    # Run regression
    model = OLS(y_clean, X_clean)
    results_ols = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    coef_name = 'treatment'
    if coef_name in results_ols.params.index:
        estimate = results_ols.params[coef_name]
        std_err = results_ols.bse[coef_name]
        p_value = results_ols.pvalues[coef_name]
        conf_int = results_ols.conf_int().loc[coef_name]
        
        # Format confidence interval
        ci_lower = conf_int[0]
        ci_upper = conf_int[1]
        
        # Count observations
        n_obs = len(y_clean)
        
        # Model summary
        model_summary = f"OLS regression of {outcome_var} on treatment, baseline_kwh, and block fixed effects"
        
        # Estimand
        estimand = "Average Intent-to-Treat Effect"
        
        # Decision notes
        decision_notes = [
            f"Using HC2 robust standard errors",
            f"Sample size: {n_obs} observations",
            f"Outcome variable: {outcome_var}",
            "Block fixed effects included: development x bedroom_block combinations"
        ]
        
        # Create result object
        result_obj = {
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_obs),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand,
            "decision_notes": decision_notes
        }
        
        results.append(result_obj)

# Output JSON
print(json.dumps(results))