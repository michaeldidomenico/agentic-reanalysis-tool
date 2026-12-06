import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0003/input/raw_data/hud_energy.xlsx')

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

# Define the model formula components
# Y = β₀ + β₁*Treatment + β₂*Baseline + β₃*MissingBaseline + α_b + ε
# Where α_b represents block fixed effects

# For one-week outcome
def analyze_outcome(df, outcome_col, valid_col, estimand_name):
    # Filter data based on validity of outcome period
    mask = df[valid_col] == 1
    df_filtered = df[mask].copy()
    
    # Drop rows with missing outcome values
    df_filtered = df_filtered.dropna(subset=[outcome_col])
    
    # Prepare variables for regression
    X = df_filtered[['treatment', 'baseline_kwh']]
    X['intercept'] = 1
    
    # Create block indicators (development x bedroom_block)
    df_filtered['block'] = df_filtered['development'].astype(str) + '_' + df_filtered['bedroom_block'].astype(str)
    block_dummies = pd.get_dummies(df_filtered['block'], prefix='block')
    
    # Combine predictors
    X = pd.concat([X, block_dummies], axis=1)
    
    y = df_filtered[outcome_col]
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient for treatment
    treatment_coef = results.params['treatment']
    treatment_se = results.bse['treatment']
    treatment_pvalue = results.pvalues['treatment']
    
    # Calculate 95% CI
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Model summary string
    model_summary = f"OLS with HC2 standard errors, {len(df_filtered)} observations"
    
    # Decision notes
    decision_notes = [
        f"Analytic sample includes {len(df_filtered)} units with valid {outcome_col} data",
        "Model includes treatment indicator, baseline kWh, and block fixed effects",
        "Standard errors are heteroskedasticity-robust (HC2)"
    ]
    
    return {
        "outcome": outcome_col,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pvalue),
        "n_analytic": int(len(df_filtered)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run analyses for both outcomes
results = []

# One-week analysis
one_week_result = analyze_outcome(
    df, 
    'week1_kwh', 
    'valid_week1',
    'Average ITT effect on weekly energy use'
)
results.append(one_week_result)

# Eight-week analysis
eight_week_result = analyze_outcome(
    df, 
    'week8_kwh', 
    'valid_week8',
    'Average ITT effect on eight-week energy use'
)
results.append(eight_week_result)

# Print JSON output
print(json.dumps(results, indent=2))