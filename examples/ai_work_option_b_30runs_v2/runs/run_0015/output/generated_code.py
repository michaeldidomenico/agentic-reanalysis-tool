import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0015/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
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

# Define the outcome periods and corresponding columns
outcomes = [
    {'name': 'week1_kwh', 'weeks': 1},
    {'name': 'week8_kwh', 'weeks': 8}
]

# Prepare results list
results = []

for outcome in outcomes:
    outcome_name = outcome['name']
    
    # Create a subset with complete data for the current outcome
    subset = df.dropna(subset=['treatment', 'baseline_kwh', outcome_name])
    
    # Add block fixed effects (development x bedroom_block)
    subset['dev_bedroom'] = subset['development'].astype(str) + '_' + subset['bedroom_block'].astype(str)
    
    # Create dummy variables for block fixed effects (excluding the first one)
    block_dummies = pd.get_dummies(subset['dev_bedroom'], prefix='block')
    
    # Prepare the model matrix
    X = pd.concat([
        pd.DataFrame({'treatment': subset['treatment']}),
        pd.DataFrame({'baseline_kwh': subset['baseline_kwh']}),
        block_dummies
    ], axis=1)
    
    # Drop one dummy variable to avoid perfect multicollinearity
    X = X.drop(columns=[X.columns[-1]])  # drop last column
    
    # Add intercept
    X['intercept'] = 1
    
    # Ensure no missing values in model variables
    model_data = pd.concat([subset[outcome_name], X], axis=1).dropna()
    
    y = model_data[outcome_name]
    X_model = model_data[X.columns]
    
    # Fit OLS model
    model = OLS(y, X_model)
    results_ols = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = results_ols.params['treatment']
    treatment_se = results_ols.bse['treatment']
    treatment_pvalue = results_ols.pvalues['treatment']
    
    # Calculate 95% CI
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Number of observations
    n_obs = len(model_data)
    
    # Create model summary string
    model_summary = f"OLS regression with HC2 standard errors. Outcome: {outcome_name}. Treatment effect: {treatment_coef:.4f} ({treatment_se:.4f}). P-value: {treatment_pvalue:.4f}"
    
    # Determine estimand
    if outcome['weeks'] == 1:
        estimand = "Average daily energy use reduction in the week after receiving the first feedback letter"
    else:
        estimand = "Average daily energy use reduction over eight weeks after receiving four feedback letters"
    
    # Decision notes
    decision_notes = [
        f"Model includes treatment indicator, baseline energy use, and block fixed effects",
        f"Standard errors are heteroskedasticity-robust (HC2)",
        f"Analytic sample size: {n_obs}",
        f"Estimand: {estimand}"
    ]
    
    # Append result
    results.append({
        "outcome": outcome_name,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pvalue),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand,
        "decision_notes": decision_notes
    })

# Output results as JSON
print(json.dumps(results, indent=2))