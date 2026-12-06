import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0014/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(data_path)

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Calculate average daily energy use for one week and eight week periods
# For one week (August 22 - August 28): 7 days
# For eight week (August 22 - October 16): 56 days

# Convert kWh values to average daily kWh
df['avg_daily_week1'] = df['week1_kwh'] / 7.0
df['avg_daily_week8'] = df['week8_kwh'] / 56.0

# Create indicator for missing baseline data (not explicitly provided, assuming baseline_kwh is always available)
df['missing_baseline'] = 0

# Prepare data for modeling
# Remove rows with missing outcome variables
df_model_week1 = df.dropna(subset=['avg_daily_week1', 'treatment', 'baseline_kwh', 'development', 'bedroom_block'])
df_model_week8 = df.dropna(subset=['avg_daily_week8', 'treatment', 'baseline_kwh', 'development', 'bedroom_block'])

# Function to run regression and return results
def run_regression(df, outcome_var, estimand_name):
    # Define model formula components
    y = df[outcome_var]
    X = df[['treatment', 'baseline_kwh', 'development', 'bedroom_block', 'missing_baseline']]
    
    # Add intercept
    X = sm.add_constant(X)
    
    # Fit OLS model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment effect)
    coef = results.params['treatment']
    se = results.bse['treatment']
    pval = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Number of observations
    n_obs = len(results.resid)
    
    # Model summary string
    model_summary = f"OLS regression with HC2 standard errors. Dependent variable: {outcome_var}"
    
    # Decision notes
    decision_notes = [
        f"Model includes: treatment, baseline_kwh, development, bedroom_block, missing_baseline",
        f"Sample size: {n_obs} observations",
        "Missing data handled by listwise deletion",
        "Standard errors are heteroskedasticity-robust (HC2)"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run regressions
try:
    import statsmodels.api as sm
except ImportError:
    # Fallback if statsmodels is not available
    raise ImportError("statsmodels package is required")

# Run one-week analysis
result_week1 = run_regression(df_model_week1, 'avg_daily_week1', 'Average daily energy use reduction in one week')

# Run eight-week analysis  
result_week8 = run_regression(df_model_week8, 'avg_daily_week8', 'Average daily energy use reduction in eight weeks')

# Output results as JSON
results = [result_week1, result_week8]
print(json.dumps(results, indent=2))