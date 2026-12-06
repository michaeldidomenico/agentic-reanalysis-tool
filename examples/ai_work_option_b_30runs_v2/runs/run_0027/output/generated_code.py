import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0027/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
df['bedroom_block'] = df['bedrooms'].map({
    1: 1,  # efficiency, studio, 1 bedroom
    2: 2,  # 2 bedroom
    3: 3,  # 3 bedroom
    4: 4,  # 4 bedroom
    5: 4,  # 5 bedroom
    6: 4   # 6 bedroom (assumed to be 4+ bedroom)
})

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For one-week analysis
week1_df = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])
week1_df['avg_daily_kwh'] = week1_df['week1_kwh'] / 7  # Convert to daily average

# For eight-week analysis
week8_df = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
week8_df['avg_daily_kwh'] = week8_df['week8_kwh'] / 56  # Convert to daily average

# Define function to run regression and return results
def run_regression(df_subset, outcome_var, treatment_var, covariates, block_vars):
    # Prepare data
    y = df_subset[outcome_var]
    X = df_subset[[treatment_var] + covariates]
    
    # Add block fixed effects
    for block_var in block_vars:
        dummies = pd.get_dummies(df_subset[block_var], prefix=block_var, drop_first=True)
        X = pd.concat([X, dummies], axis=1)
    
    # Drop rows with missing values in any of the variables
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y.name]
    X_clean = clean_data[X.columns]
    
    # Run regression
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        
        # Calculate 95% confidence interval
        ci_lower = estimate - 1.96 * std_err
        ci_upper = estimate + 1.96 * std_err
        
        # Number of observations
        n_obs = len(clean_data)
        
        # Model summary
        model_summary = f"OLS regression with HC2 standard errors. Coefficient for {coef_name}: {estimate:.4f} (SE: {std_err:.4f})"
        
        return {
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(n_obs),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": f"Average ITT effect of treatment on {outcome_var}",
            "decision_notes": [
                "Using HC2 robust standard errors",
                "Block fixed effects included for development x bedroom group combinations",
                "Baseline energy use included as covariate"
            ]
        }
    else:
        return None

# Run regressions
results = []

# One-week analysis
week1_results = run_regression(
    week1_df,
    'avg_daily_kwh',
    'treatment',
    ['baseline_kwh'],
    ['block']
)
if week1_results:
    results.append(week1_results)

# Eight-week analysis  
week8_results = run_regression(
    week8_df,
    'avg_daily_kwh',
    'treatment',
    ['baseline_kwh'],
    ['block']
)
if week8_results:
    results.append(week8_results)

# Print results as JSON
print(json.dumps(results, indent=2))