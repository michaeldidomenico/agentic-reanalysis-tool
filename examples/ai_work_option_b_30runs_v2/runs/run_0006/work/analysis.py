import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0006/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:  # 2 bedroom
        return 2
    elif row['bedrooms'] == 4:  # 3 bedroom
        return 3
    elif row['bedrooms'] in [5, 6]:  # 4 bedroom, 5 bedroom
        return 4
    else:
        return 4  # fallback

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define block variable for fixed effects
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to compute average daily energy use
def compute_avg_daily_energy(kwh_column, valid_column):
    # For this implementation, we'll assume the outcome periods are already calculated
    # in the dataset as week1_kwh and week8_kwh
    return df[kwh_column]

# Prepare data for one-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'baseline_kwh', 'treatment'])

# Prepare data for eight-week analysis  
df_week8 = df.dropna(subset=['week8_kwh', 'baseline_kwh', 'treatment'])

# Create block fixed effects
df_week1 = pd.get_dummies(df_week1, columns=['block'], prefix='block')
df_week8 = pd.get_dummies(df_week8, columns=['block'], prefix='block')

# Define model formula components
X_week1 = df_week1[['treatment', 'baseline_kwh'] + [col for col in df_week1.columns if col.startswith('block_')]]
X_week8 = df_week8[['treatment', 'baseline_kwh'] + [col for col in df_week8.columns if col.startswith('block_')]]

y_week1 = df_week1['week1_kwh']
y_week8 = df_week8['week8_kwh']

# Fit models using OLS with HC2 standard errors
model_week1 = OLS(y_week1, X_week1).fit(cov_type='HC2')
model_week8 = OLS(y_week8, X_week8).fit(cov_type='HC2')

# Extract results
def extract_results(model, outcome_var, estimand_name, n_analytic):
    coef = model.params['treatment']
    se = model.bse['treatment']
    p_value = model.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = coef - 1.96 * se
    ci_upper = coef + 1.96 * se
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}"
    
    # Decision notes
    decision_notes = [
        "Using standard OLS with HC2 robust standard errors",
        "Model includes treatment indicator, baseline energy use, and block fixed effects",
        "Missing data excluded via listwise deletion"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(n_analytic),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Generate results
result_week1 = extract_results(
    model_week1, 
    "week1_kwh", 
    "Average ITT effect on one-week energy use", 
    len(df_week1)
)

result_week8 = extract_results(
    model_week8, 
    "week8_kwh", 
    "Average ITT effect on eight-week energy use", 
    len(df_week8)
)

# Output JSON array
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))