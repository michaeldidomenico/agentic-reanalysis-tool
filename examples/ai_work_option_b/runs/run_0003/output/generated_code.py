import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b/runs/run_0003/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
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

# Define the analysis functions
def run_analysis(df, outcome_col, outcome_name, weeks_considered):
    """
    Run regression analysis for specified outcome
    """
    # Prepare data - drop missing values for the key variables
    model_df = df[['treatment', 'baseline_kwh', 'development', 'bedroom_block', outcome_col]].dropna()
    
    # Create block indicators (development x bedroom_block)
    model_df['dev_block'] = model_df['development'].astype(str) + '_' + model_df['bedroom_block'].astype(str)
    
    # Create dummy variables for blocks
    block_dummies = pd.get_dummies(model_df['dev_block'], prefix='block')
    
    # Combine with other variables
    X = pd.concat([
        model_df[['treatment', 'baseline_kwh']], 
        block_dummies
    ], axis=1)
    
    y = model_df[outcome_col]
    
    # Fit OLS model
    model = OLS(y, X).fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    try:
        estimate = model.params['treatment']
        se = model.bse['treatment']
        p_value = model.pvalues['treatment']
        
        # Calculate 95% CI
        ci_lower = estimate - 1.96 * se
        ci_upper = estimate + 1.96 * se
        
        # Get sample size
        n_analytic = len(model_df)
        
        # Model summary string
        model_summary = f"OLS with HC2 standard errors. {len(X.columns)} covariates including block fixed effects."
        
        # Estimand description
        estimand = f"Average ITT effect on {outcome_name} over {weeks_considered} weeks"
        
        # Decision notes
        decision_notes = [
            f"Sample size: {n_analytic} units",
            f"Model includes: treatment indicator, baseline kWh, block fixed effects",
            "Missing data handled by listwise deletion"
        ]
        
        return {
            "outcome": outcome_col,
            "estimate": float(estimate),
            "standard_error": float(se),
            "p_value": float(p_value),
            "n_analytic": int(n_analytic),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand,
            "decision_notes": decision_notes
        }
    except KeyError:
        # If treatment coefficient is not found, return None
        return None

# Run both analyses
results = []

# One week analysis
result_one_week = run_analysis(df, 'week1_kwh', 'daily energy use', 'one')
if result_one_week:
    results.append(result_one_week)

# Eight week analysis  
result_eight_week = run_analysis(df, 'week8_kwh', 'daily energy use', 'eight')
if result_eight_week:
    results.append(result_eight_week)

# Print results as JSON
print(json.dumps(results))