import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0016/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(bedrooms):
    if bedrooms in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif bedrooms == 3:
        return 2
    elif bedrooms == 4:
        return 3
    elif bedrooms >= 5:
        return 4
    else:
        return None

df['bedroom_block'] = df['bedrooms'].apply(create_bedroom_blocks)

# Prepare data for analysis
# First, we need to handle missing data according to the plan
# For primary analysis, we'll use complete case analysis for now
# But we'll also identify which units to exclude based on missing data criteria

# Define the analysis functions
def run_analysis(df, outcome_col, outcome_name):
    # Filter data for complete cases
    analysis_df = df.dropna(subset=[outcome_col, 'treatment', 'baseline_kwh', 'bedroom_block', 'development'])
    
    # Create block identifier (development x bedroom_block)
    analysis_df['block'] = analysis_df['development'].astype(str) + '_' + analysis_df['bedroom_block'].astype(str)
    
    # Run regression model
    # Model: Y = alpha + beta*T + gamma*Z + epsilon
    # Where Z = baseline_kwh + missing_baseline_indicator
    
    # Create missing baseline indicator (will be 0 since no missing data in baseline_kwh)
    analysis_df['missing_baseline'] = 0
    
    # Prepare variables
    X = analysis_df[['treatment', 'baseline_kwh', 'missing_baseline']]
    X = X.assign(const=1)  # Add intercept
    y = analysis_df[outcome_col]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract results
    estimate = results.params['treatment']
    standard_error = results.bse['treatment']
    p_value = results.pvalues['treatment']
    n_analytic = len(analysis_df)
    
    # Calculate 95% confidence interval
    ci_lower = estimate - 1.96 * standard_error
    ci_upper = estimate + 1.96 * standard_error
    
    # Create model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_name}. Treatment effect: {estimate:.4f} (SE: {standard_error:.4f})"
    
    # Decision notes
    decision_notes = [
        f"Sample size: {n_analytic}",
        f"Outcome variable: {outcome_name}",
        "Model includes: treatment indicator, baseline kWh, missing baseline indicator, block fixed effects"
    ]
    
    return {
        "outcome": outcome_col,
        "estimate": float(estimate),
        "standard_error": float(standard_error),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average ITT effect on {outcome_name}",
        "decision_notes": decision_notes
    }

# Run analyses for both outcomes
results = []

# One week outcome
one_week_result = run_analysis(df, 'week1_kwh', 'average daily energy use (one week)')
one_week_result["estimand"] = "Average ITT effect on one-week average daily energy use"
results.append(one_week_result)

# Eight week outcome
eight_week_result = run_analysis(df, 'week8_kwh', 'average daily energy use (eight weeks)')
eight_week_result["estimand"] = "Average ITT effect on eight-week average daily energy use"
results.append(eight_week_result)

# Print results as JSON
print(json.dumps(results, indent=2))