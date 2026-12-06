import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0021/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
# Block 1: efficiency; studio; 1 bedroom
# Block 2: 2 bedroom  
# Block 3: 3 bedroom
# Block 4: 4 bedroom; 5 bedroom
df['bedroom_block'] = df['bedrooms'].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4})

# Create block variable (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# For the primary analysis, we need to handle missing data appropriately
# According to the plan, we'll exclude units with missing data for more than 75% of the outcome period
# For one-week analysis, we need to exclude units where week1_kwh is missing
# For eight-week analysis, we need to exclude units where week8_kwh is missing

# One-week analysis
week1_df = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh', 'block'])
week1_df['avg_daily_kwh'] = week1_df['week1_kwh'] / 7  # Convert to average daily kWh

# Eight-week analysis  
week8_df = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh', 'block'])
week8_df['avg_daily_kwh'] = week8_df['week8_kwh'] / 56  # Convert to average daily kWh

# Function to run regression and return results
def run_regression(df, outcome_var, treatment_var='treatment', covariates=['baseline_kwh'], block_var='block'):
    # Prepare the model matrix
    X = df[[treatment_var] + covariates]
    if block_var:
        # Create dummy variables for blocks (excluding one as reference)
        blocks_dummies = pd.get_dummies(df[block_var], prefix='block', drop_first=True)
        X = pd.concat([X, blocks_dummies], axis=1)
    
    y = df[outcome_var]
    
    # Fit the model
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_name = treatment_var
    estimate = results.params[coef_name]
    std_err = results.bse[coef_name]
    p_value = results.pvalues[coef_name]
    conf_int = results.conf_int().loc[coef_name]
    
    # Create model summary
    model_summary = f"OLS regression with HC2 standard errors. Coefficient for {coef_name}: {estimate:.4f} (SE: {std_err:.4f})"
    
    return {
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(len(y)),
        "confidence_interval": [float(conf_int[0]), float(conf_int[1])],
        "model_summary": model_summary
    }

# Run one-week analysis
week1_results = run_regression(week1_df, 'avg_daily_kwh', 'treatment', ['baseline_kwh'], 'block')

# Run eight-week analysis  
week8_results = run_regression(week8_df, 'avg_daily_kwh', 'treatment', ['baseline_kwh'], 'block')

# Create result objects
results = [
    {
        "outcome": "week1_kwh",
        "estimate": week1_results["estimate"],
        "standard_error": week1_results["standard_error"],
        "p_value": week1_results["p_value"],
        "n_analytic": week1_results["n_analytic"],
        "confidence_interval": week1_results["confidence_interval"],
        "model_summary": week1_results["model_summary"],
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": [
            "Used average daily energy use for one-week outcome period",
            "Included baseline energy use as covariate",
            "Included block fixed effects (development x bedroom group)",
            "Used heteroskedasticity-robust (HC2) standard errors",
            "Excluded units with missing week1_kwh data"
        ]
    },
    {
        "outcome": "week8_kwh", 
        "estimate": week8_results["estimate"],
        "standard_error": week8_results["standard_error"],
        "p_value": week8_results["p_value"],
        "n_analytic": week8_results["n_analytic"],
        "confidence_interval": week8_results["confidence_interval"],
        "model_summary": week8_results["model_summary"],
        "estimand": "Average Intent-to-Treat Effect",
        "decision_notes": [
            "Used average daily energy use for eight-week outcome period",
            "Included baseline energy use as covariate",
            "Included block fixed effects (development x bedroom group)", 
            "Used heteroskedasticity-robust (HC2) standard errors",
            "Excluded units with missing week8_kwh data"
        ]
    }
]

print(json.dumps(results))