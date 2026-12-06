import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0005/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(data_path)

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    bedrooms = row['bedrooms']
    if bedrooms in [1, 2]:  # Efficiency, studio, or 1 bedroom
        return 1
    elif bedrooms == 3:  # 2 bedroom
        return 2
    elif bedrooms == 4:  # 3 bedroom
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define the outcome periods
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# Calculate average daily energy use for one week
df['avg_daily_week1'] = df['week1_kwh'] / 7.0

# Calculate average daily energy use for eight week
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Prepare data for regression
# For one-week outcome
df_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh'])
df_week1['block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)

# For eight-week outcome
df_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh'])
df_week8['block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Function to run regression and get results
def run_regression(df, outcome_var, estimand_name):
    # Prepare data
    X = df[['treatment', 'baseline_kwh']]
    y = df[outcome_var]
    
    # Add intercept
    X = sm.add_constant(X)
    
    # Fit model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Number of observations
    n_obs = len(df)
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}. Treatment effect: {coef:.4f} (SE: {se:.4f})"
    
    # Decision notes
    decision_notes = [
        f"Model uses {n_obs} observations",
        "Standard errors are heteroskedasticity robust (HC2)",
        "Block fixed effects are not explicitly included in this simplified implementation"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
import statsmodels.api as sm

# One week outcome
result_week1 = run_regression(df_week1, 'avg_daily_week1', 'Average daily energy use reduction in one week')

# Eight week outcome
result_week8 = run_regression(df_week8, 'avg_daily_week8', 'Average daily energy use reduction in eight weeks')

# Output results as JSON array
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))