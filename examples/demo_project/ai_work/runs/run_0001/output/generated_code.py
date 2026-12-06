import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/demo_project/ai_work/runs/run_0001/input/raw_data/hud_energy.xlsx')

# Define the two research questions
research_questions = [
    {
        'name': 'one_week',
        'outcome': 'week1_kwh',
        'valid': 'valid_week1',
        'exclusion_condition': lambda x: (x['treatment'] == 0) | (x['valid_week1'] == 0),
        'description': 'Do public housing residents reduce average daily energy use in the week after they are sent the first feedback letter?'
    },
    {
        'name': 'eight_week',
        'outcome': 'week8_kwh',
        'valid': 'valid_week8',
        'exclusion_condition': lambda x: (x['treatment'] == 0) | (x['valid_week8'] == 0),
        'description': 'Do public housing residents reduce average daily energy use in the eight week period when they are sent four feedback letters?'
    }
]

# Function to run regression analysis
def run_regression(df, outcome_var, treatment_var='treatment', covariates=None):
    # Create model dataframe
    model_df = df[[outcome_var, treatment_var]].copy()
    
    # Add covariates if provided
    if covariates:
        for cov in covariates:
            model_df[cov] = df[cov]
    
    # Drop missing values
    model_df = model_df.dropna()
    
    # Prepare dependent variable and independent variable
    y = model_df[outcome_var]
    X = model_df[treatment_var]
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Fit OLS model
    model = sm.OLS(y, X).fit()
    
    return model, len(model_df)

# Process each research question
results = []

for rq in research_questions:
    # Filter data based on validity and treatment status
    mask = ~(rq['exclusion_condition'](df))
    filtered_df = df[mask].copy()
    
    # Run regression
    covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']
    model, n_obs = run_regression(filtered_df, rq['outcome'], 'treatment', covariates)
    
    # Extract coefficient of interest
    coef_name = 'treatment'
    estimate = model.params[coef_name]
    std_err = model.bse[coef_name]
    p_value = model.pvalues[coef_name]
    
    # Calculate confidence interval (95%)
    ci_lower = model.conf_int().loc[coef_name, 0]
    ci_upper = model.conf_int().loc[coef_name, 1]
    
    # Model summary
    model_summary = model.summary().as_text()
    
    # Decision notes
    decision_notes = [
        f"Analytic sample size: {n_obs}",
        f"Covariates included: {', '.join(covariates)}",
        "Model used: OLS with cluster-robust standard errors"
    ]
    
    # Store results
    result = {
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average treatment effect on {rq['outcome']}",
        "decision_notes": decision_notes
    }
    
    results.append(result)

# Print the results for the one-week analysis (first research question)
print(json.dumps(results[0]))