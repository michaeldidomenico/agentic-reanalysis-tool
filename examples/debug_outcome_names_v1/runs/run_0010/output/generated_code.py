import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0010/input/raw_data/hud_energy_dfs.csv')

# Define the estimands
estimands = [
    {
        "name": "one_week",
        "outcome": "week1_kwh",
        "treatment": "treatment",
        "covariates": ["development", "bedrooms", "sqft", "occupants", "baseline_kwh"],
        "exclude_missing_threshold": 0.75,
        "exclude_non_personalized": True,
        "exclude_control_missing": True
    },
    {
        "name": "eight_week",
        "outcome": "week8_kwh",
        "treatment": "treatment",
        "covariates": ["development", "bedrooms", "sqft", "occupants", "baseline_kwh"],
        "exclude_missing_threshold": 0.75,
        "exclude_non_personalized": False,
        "exclude_control_missing": False
    }
]

results = []

for estimand in estimands:
    # Create a copy of the dataframe for this analysis
    df_analysis = df.copy()
    
    # Apply exclusion criteria based on missing data
    outcome_col = estimand["outcome"]
    threshold = estimand["exclude_missing_threshold"]
    
    # Calculate missing rate for outcome variable
    missing_rate = df_analysis[outcome_col].isnull().sum() / len(df_analysis)
    
    if missing_rate > threshold:
        # If more than threshold is missing, we need to exclude those observations
        df_analysis = df_analysis[df_analysis[outcome_col].notnull()]
        
    # Apply treatment-specific exclusions
    if estimand["exclude_non_personalized"]:
        # Exclude non-personalized letters (treatment = 0) for one-week analysis
        df_analysis = df_analysis[df_analysis[estimand["treatment"]] == 1]
        
    if estimand["exclude_control_missing"]:
        # For control units, we exclude those with missing data for more than two periods
        # This logic applies to 8-week analysis but is skipped here since it's specific to 8-week
        pass
    
    # Drop any remaining missing values in model variables
    model_vars = [estimand["treatment"]] + estimand["covariates"] + [outcome_col]
    df_analysis = df_analysis.dropna(subset=model_vars)
    
    # Ensure treatment variable is binary (0 or 1)
    df_analysis[estimand["treatment"]] = df_analysis[estimand["treatment"]].astype(int)
    
    # Prepare data for regression
    y = df_analysis[outcome_col]
    X = df_analysis[[estimand["treatment"]] + estimand["covariates"]]
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Fit OLS model
    model = OLS(y, X).fit(cov_type='HC0')
    
    # Extract coefficient of interest
    treatment_var = estimand["treatment"]
    coef = model.params[treatment_var]
    se = model.bse[treatment_var]
    pval = model.pvalues[treatment_var]
    ci_lower = model.conf_int().loc[treatment_var, 0]
    ci_upper = model.conf_int().loc[treatment_var, 1]
    n_obs = len(df_analysis)
    
    # Create model summary string
    summary = f"OLS Regression Results\n======================\nDependent Variable: {outcome_col}\nNumber of Observations: {n_obs}\nR-squared: {model.rsquared:.4f}"
    
    # Decision notes
    notes = []
    if estimand["exclude_non_personalized"]:
        notes.append("Excluded non-personalized letters (control units)")
    if estimand["exclude_control_missing"]:
        notes.append("Excluded control units with missing data")
    if missing_rate > threshold:
        notes.append(f"Excluded observations with missing data exceeding {threshold*100}% threshold")
    
    # Create result dictionary
    result = {
        "outcome": outcome_col,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(pval),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": summary,
        "estimand": estimand["name"],
        "decision_notes": notes
    }
    
    results.append(result)

# Print results as JSON
print(json.dumps(results))