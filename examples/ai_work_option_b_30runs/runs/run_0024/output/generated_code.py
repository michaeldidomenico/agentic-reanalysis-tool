import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0024/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For the primary analysis, we need to handle missing data according to the plan
# We'll filter out units with missing baseline data (which should be none based on data profile)
# But we need to handle missing outcome data according to the plan

# Define the two primary research questions
research_questions = [
    {
        'name': 'one_week',
        'outcome_var': 'week1_kwh',
        'valid_var': 'valid_week1',
        'description': 'Do public housing residents reduce average daily energy use in the week after they are sent the first feedback letter'
    },
    {
        'name': 'eight_week',
        'outcome_var': 'week8_kwh',
        'valid_var': 'valid_week8',
        'description': 'Do public housing residents reduce average daily energy use in the eight week period when they are sent four feedback letters'
    }
]

results = []

for rq in research_questions:
    # Filter data for this analysis
    # Keep only units where the outcome is valid (no missing data for the outcome period)
    subset_df = df[df[rq['valid_var']] == 1].copy()
    
    # Calculate average daily energy use for the outcome period
    # Based on plan: Y = t1 - t0 where t0 is start of period, t1 is end of period
    # Since we already have the weekly totals, we just need to convert to daily average
    # The plan says to divide aggregate energy use by number of days in outcome period
    
    # For one week: 7 days; for eight weeks: 56 days
    if rq['name'] == 'one_week':
        days_in_period = 7
    else:
        days_in_period = 56
    
    # Create average daily energy use variable
    subset_df['avg_daily_energy'] = subset_df[rq['outcome_var']] / days_in_period
    
    # Prepare variables for regression
    y = subset_df['avg_daily_energy']
    treatment = subset_df['treatment']
    baseline = subset_df['baseline_kwh']
    
    # Create block dummies
    blocks = pd.get_dummies(subset_df['block'], prefix='block')
    
    # Combine all regressors
    X = pd.concat([pd.DataFrame({'treatment': treatment}), 
                   pd.DataFrame({'baseline': baseline}), 
                   blocks], axis=1)
    
    # Remove any rows with missing values in the model variables
    clean_data = pd.concat([y, treatment, baseline, pd.DataFrame(blocks)], axis=1).dropna()
    
    y_clean = clean_data[y.name]
    X_clean = clean_data.drop(columns=[y.name])
    
    # Fit the model
    model = OLS(y_clean, X_clean)
    fitted_model = model.fit(cov_type='HC2')  # HC2 robust standard errors
    
    # Extract coefficient of interest (treatment effect)
    coef_name = 'treatment'
    estimate = fitted_model.params[coef_name]
    standard_error = fitted_model.bse[coef_name]
    p_value = fitted_model.pvalues[coef_name]
    
    # Calculate 95% confidence interval
    ci_lower = fitted_model.conf_int().loc[coef_name, 0]
    ci_upper = fitted_model.conf_int().loc[coef_name, 1]
    
    # Number of observations in analytic sample
    n_analytic = len(clean_data)
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {rq['outcome_var']}. Treatment effect of interest: {coef_name}"
    
    # Estimand description
    estimand = f"Average intent-to-treat effect of energy-use feedback letter(s) on {rq['outcome_var']}"
    
    # Decision notes
    decision_notes = [
        f"Analytic sample size: {n_analytic} units",
        "Block fixed effects included (development x bedroom group)",
        "Baseline energy use included as covariate",
        "Robust (HC2) standard errors used"
    ]
    
    # Add result to list
    results.append({
        "outcome": rq['outcome_var'],
        "estimate": float(estimate),
        "standard_error": float(standard_error),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": decision_notes
    })

# Print results as JSON array
print(json.dumps(results, indent=2))