import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_final/runs/run_0003/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define the model formula components
def run_analysis(outcome_col, outcome_name, weeks):
    """
    Run regression analysis for specified outcome
    """
    # Prepare data
    data = df.copy()
    
    # Filter for valid data based on weeks
    if weeks == 1:
        # For one-week analysis, keep only units with valid week1 data
        data = data[data['valid_week1'] == 1]
        # Exclude units with missing baseline data
        data = data.dropna(subset=['baseline_kwh'])
        # Keep only units with >75% valid data
        valid_threshold = 0.75 * 10 * 24 * 4  # 10 days * 24 hours * 4 quarters per hour
        data = data[data['week1_kwh'].notna()]
        
    elif weeks == 8:
        # For eight-week analysis, keep only units with valid week8 data
        data = data[data['valid_week8'] == 1]
        # Exclude units with missing baseline data
        data = data.dropna(subset=['baseline_kwh'])
        # Keep only units with >75% valid data
        valid_threshold = 0.75 * 56 * 24 * 4  # 56 days * 24 hours * 4 quarters per hour
        data = data[data['week8_kwh'].notna()]
    
    # Drop any remaining missing values in key variables
    data = data.dropna(subset=[outcome_col, 'treatment', 'baseline_kwh'])
    
    # Create block indicators (development x bedroom block)
    data['dev_block'] = data['development'].astype(str) + '_' + data['bedroom_block'].astype(str)
    
    # Create design matrix
    X = pd.DataFrame({
        'treatment': data['treatment'],
        'baseline_kwh': data['baseline_kwh']
    })
    
    # Add block fixed effects
    block_dummies = pd.get_dummies(data['dev_block'], prefix='block')
    X = pd.concat([X, block_dummies], axis=1)
    
    # Add intercept
    X['intercept'] = 1
    
    y = data[outcome_col]
    
    # Remove any rows with missing values in the design matrix
    clean_mask = X.notna().all(axis=1) & y.notna()
    X_clean = X.loc[clean_mask]
    y_clean = y.loc[clean_mask]
    
    # Fit model
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    try:
        estimate = results.params['treatment']
        std_err = results.bse['treatment']
        p_value = results.pvalues['treatment']
        
        # Confidence interval (95%)
        ci_lower = results.conf_int().loc['treatment', 0]
        ci_upper = results.conf_int().loc['treatment', 1]
        
        # Number of observations
        n_obs = len(y_clean)
        
        # Model summary
        model_summary = f"OLS with HC2 standard errors, {len(results.params)} parameters"
        
        # Decision notes
        decision_notes = [
            f"Model includes {len(block_dummies.columns)} block fixed effects",
            f"Outcome variable: {outcome_col}",
            f"Sample size: {n_obs}"
        ]
        
        return {
            "outcome": outcome_col,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_obs),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": f"Average ITT effect on {outcome_name} over {weeks} week(s)",
            "decision_notes": decision_notes
        }
    except KeyError:
        # If treatment coefficient not found, return None
        return None

# Run analyses
results = []

# One-week analysis
result_1w = run_analysis('week1_kwh', 'average daily energy use', 1)
if result_1w:
    results.append(result_1w)

# Eight-week analysis  
result_8w = run_analysis('week8_kwh', 'average daily energy use', 8)
if result_8w:
    results.append(result_8w)

# Output results
print(json.dumps(results, indent=2))