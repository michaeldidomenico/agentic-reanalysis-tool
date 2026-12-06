import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/demo_project/ai_work/runs/run_0003/input/raw_data/hud_energy.xlsx')

# Define the model formula
def run_analysis(df_subset, outcome_var, estimand):
    # Prepare data
    y = df_subset[outcome_var]
    treatment = df_subset['treatment']
    
    # Include covariates
    covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']
    X = df_subset[covariates]
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Drop rows with any missing values in model variables
    model_data = pd.concat([y, treatment, X], axis=1).dropna()
    
    y_model = model_data[y.name]
    X_model = model_data[[col for col in model_data.columns if col != y.name]]
    
    # Fit the model
    model = sm.OLS(y_model, X_model).fit()
    
    # Extract coefficient for treatment
    treatment_coef = model.params['treatment']
    treatment_se = model.bse['treatment']
    treatment_pval = model.pvalues['treatment']
    
    # Calculate 95% confidence interval
    ci_lower, ci_upper = model.conf_int().loc['treatment']
    
    # Number of observations
    n_obs = len(model_data)
    
    # Model summary
    model_summary = model.summary().as_text()
    
    return {
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": [
            f"Model includes {len(covariates)} covariates: {', '.join(covariates)}",
            "Missing data handled by listwise deletion",
            "95% confidence interval computed using t-distribution"
        ]
    }

# For one-week analysis
# Exclusion criteria: units with missing data for more than 75% of the outcome period
# Since we're using valid_week1 flag, we'll filter based on that
one_week_df = df[df['valid_week1'] == 1].copy()

# Exclusion: units sent non-personalized letters (control units) - 
# This means we need to exclude control units (treatment=0) 
# as per hard constraint for one-week effects
one_week_df = one_week_df[one_week_df['treatment'] == 1]

# Run analysis for one week
result_one_week = run_analysis(one_week_df, 'week1_kwh', 'Average daily energy use reduction in one week')

# For eight-week analysis
# Exclusion criteria: units with missing data for more than 75% of the outcome period
eight_week_df = df[df['valid_week8'] == 1].copy()

# Exclusion: units sent more than two non-personalized letters
# This requires identifying units that received more than two non-personalized letters
# We'll assume treatment=1 means personalized letters, so we exclude treatment=0
eight_week_df = eight_week_df[eight_week_df['treatment'] == 1]

# Run analysis for eight week
result_eight_week = run_analysis(eight_week_df, 'week8_kwh', 'Average daily energy use reduction in eight weeks')

# Output the result for the one-week analysis (as primary output)
print(json.dumps(result_one_week))