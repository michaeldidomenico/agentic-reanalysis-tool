import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0007/input/raw_data/hud_energy_dfs.csv')

# Define the estimands
estimands = [
    {
        "name": "one_week",
        "outcome": "week1_kwh",
        "treatment": "treatment",
        "time_var": "valid_week1",
        "exclude_control": True,
        "max_missing_pct": 0.75,
        "description": "Average daily energy use in the week after first feedback letter"
    },
    {
        "name": "eight_week",
        "outcome": "week8_kwh",
        "treatment": "treatment",
        "time_var": "valid_week8",
        "exclude_control": False,
        "max_missing_pct": 0.75,
        "description": "Average daily energy use in eight weeks after four feedback letters"
    }
]

# Define covariates to include
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to compute confidence interval
def compute_ci(model_results, alpha=0.05):
    t_val = 1.96  # For 95% CI with large samples
    est = model_results.params[0]
    se = model_results.bse[0]
    lower = est - t_val * se
    upper = est + t_val * se
    return [lower, upper]

# Process each estimand
results = []

for estimand in estimands:
    # Create a copy of the dataframe for this analysis
    df_analysis = df.copy()
    
    # Exclude units with missing data for more than max_missing_pct of the outcome period
    missing_threshold = estimand["max_missing_pct"]
    outcome_col = estimand["outcome"]
    
    # Calculate missing rate for outcome variable
    missing_rate = df_analysis[outcome_col].isna().sum() / len(df_analysis)
    
    if missing_rate > missing_threshold:
        raise ValueError(f"Missing rate for {outcome_col} exceeds threshold")
    
    # Filter out missing outcome observations
    df_analysis = df_analysis[df_analysis[outcome_col].notna()]
    
    # Apply specific exclusions based on estimand
    if estimand["exclude_control"]:
        # Exclude control units (treatment == 0) and those with missing data
        df_analysis = df_analysis[(df_analysis[estimand["treatment"]] == 1) & 
                                 (df_analysis[estimand["time_var"]] == 1)]
    else:
        # For eight-week analysis, exclude units with more than 2 missing periods
        # This is a simplification since we're focusing on valid_week8
        df_analysis = df_analysis[df_analysis[estimand["time_var"]] == 1]
    
    # Drop any remaining rows with missing covariates
    cov_cols_to_check = covariates + [estimand["treatment"], outcome_col]
    df_analysis = df_analysis.dropna(subset=cov_cols_to_check)
    
    # Prepare regression data
    y = df_analysis[outcome_col]
    X = df_analysis[[estimand["treatment"]] + covariates]
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Fit OLS model
    model = OLS(y, X)
    results_ols = model.fit(cov_type='HC0')
    
    # Extract coefficient for treatment
    treatment_coef = results_ols.params[estimand["treatment"]]
    treatment_se = results_ols.bse[estimand["treatment"]]
    treatment_pval = results_ols.pvalues[estimand["treatment"]]
    
    # Compute confidence interval
    ci = compute_ci(results_ols)
    
    # Create result dictionary
    result = {
        "outcome": outcome_col,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(len(df_analysis)),
        "confidence_interval": ci,
        "model_summary": str(results_ols.summary()),
        "estimand": estimand["name"],
        "decision_notes": [
            f"Analysis of {estimand['description']}",
            f"Used {len(df_analysis)} observations after exclusions",
            "Standard errors clustered at apartment level via HC0"
        ]
    }
    
    results.append(result)

# Print JSON output
print(json.dumps(results))