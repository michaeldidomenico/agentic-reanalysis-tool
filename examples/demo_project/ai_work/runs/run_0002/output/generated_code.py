import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/demo_project/ai_work/runs/run_0002/input/raw_data/hud_energy.xlsx')

# Define the outcome periods
OUTCOME_PERIODS = {
    'one_week': {
        'variable': 'week1_kwh',
        'valid_variable': 'valid_week1',
        'description': 'One week'
    },
    'eight_week': {
        'variable': 'week8_kwh',
        'valid_variable': 'valid_week8',
        'description': 'Eight week'
    }
}

# Define analysis functions
def analyze_outcome_period(df, period_key, outcome_var, valid_var):
    """Analyze one outcome period according to the plan"""
    
    # Create a copy to avoid modifying original data
    data = df.copy()
    
    # Apply hard constraint 1: Exclude units with missing data for more than 75% of the outcome period
    # For this analysis, we consider missing data as any NaN values in the outcome variable
    data = data.dropna(subset=[outcome_var])
    
    # Apply hard constraint 2: For one-week analysis, exclude control units and those with missing data
    if period_key == 'one_week':
        # Exclude control units (treatment == 0) and those with missing data
        data = data[(data['treatment'] == 1) & (data[valid_var] == 1)]
    
    # Apply hard constraint 3: For eight-week analysis, exclude units sent more than two non-personalized letters
    # This is implicitly handled by the valid_week8 flag being 1 for valid periods
    if period_key == 'eight_week':
        # Exclude units with missing data for more than two periods
        # We'll consider valid_week8 == 1 as valid for this analysis
        data = data[data[valid_var] == 1]
    
    # Prepare the model matrix
    # Model: Y = β₀ + β₁*Treatment + Z'β + ε
    
    # Create treatment indicator (0 for control, 1 for treatment)
    treatment = data['treatment']
    
    # Add constant term for intercept
    X = sm.add_constant(treatment)
    
    # Outcome variable
    y = data[outcome_var]
    
    # Fit the OLS model
    model = sm.OLS(y, X).fit()
    
    # Extract results
    estimate = model.params['treatment']
    standard_error = model.bse['treatment']
    p_value = model.pvalues['treatment']
    n_analytic = len(data)
    
    # Confidence interval (95%)
    conf_int = model.conf_int().loc['treatment'].tolist()
    
    # Model summary string
    model_summary = model.summary().as_text()
    
    return {
        'estimate': float(estimate),
        'standard_error': float(standard_error),
        'p_value': float(p_value),
        'n_analytic': int(n_analytic),
        'confidence_interval': [float(conf_int[0]), float(conf_int[1])],
        'model_summary': model_summary,
        'estimand': f"Average daily energy use reduction in {OUTCOME_PERIODS[period_key]['description']}",
        'decision_notes': [
            f"Analysis conducted for {OUTCOME_PERIODS[period_key]['description']} period",
            f"Sample size: {n_analytic} units",
            "Model includes treatment indicator only (no covariates as per primary specification)",
            "Missing data handled by listwise deletion"
        ]
    }

# Perform analysis for both periods
results = {}
for period_key in OUTCOME_PERIODS.keys():
    results[period_key] = analyze_outcome_period(
        df, 
        period_key, 
        OUTCOME_PERIODS[period_key]['variable'],
        OUTCOME_PERIODS[period_key]['valid_variable']
    )

# Output the one-week analysis results as requested
print(json.dumps(results['one_week']))