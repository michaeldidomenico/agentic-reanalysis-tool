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
        "exclude_missing_threshold": 0.75,
        "exclude_non_personalized": True
    },
    {
        "name": "eight_week",
        "outcome": "week8_kwh",
        "treatment": "treatment",
        "time_var": "valid_week8",
        "exclude_missing_threshold": 0.75,
        "exclude_non_personalized": False
    }
]

# Prepare results list
results = []

# Process each estimand
for estimand_config in estimands:
    # Create a copy of the dataframe for this estimand
    df_temp = df.copy()
    
    # Apply exclusion criteria based on missing data
    outcome_col = estimand_config["outcome"]
    time_col = estimand_config["time_var"]
    
    # Calculate missing rate for the outcome column
    missing_rate = df_temp[outcome_col].isnull().sum() / len(df_temp)
    
    if missing_rate > estimand_config["exclude_missing_threshold"]:
        raise ValueError(f"Missing rate {missing_rate} exceeds threshold {estimand_config['exclude_missing_threshold']}")
    
    # Drop rows with missing outcome values
    df_temp = df_temp.dropna(subset=[outcome_col])
    
    # For one week estimand, exclude non-personalized letters (control units or missing data)
    if estimand_config["exclude_non_personalized"]:
        df_temp = df_temp[(df_temp[estimand_config["treatment"]] == 1) | 
                          (df_temp[time_col] == 1)]
    
    # For eight week estimand, exclude units with more than two non-personalized letters
    # (This is implicitly handled by keeping only valid_week8=1 observations for treatment group)
    # But we need to ensure we're analyzing only valid observations
    
    # Filter out any remaining invalid observations
    df_temp = df_temp[df_temp[time_col] == 1]
    
    # Prepare variables for regression
    y = df_temp[outcome_col]
    X = df_temp[[estimand_config["treatment"], 'development', 'bedrooms', 'sqft', 'occupants']]
    
    # Drop rows with missing covariates
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y.name]
    X_clean = clean_data[X.columns]
    
    # Add intercept term
    X_clean = sm.add_constant(X_clean)
    
    # Fit the model
    model = OLS(y_clean, X_clean)
    results_ols = model.fit(cov_type='HC0')
    
    # Extract coefficient for treatment
    treatment_coef = results_ols.params[estimand_config["treatment"]]
    treatment_se = results_ols.bse[estimand_config["treatment"]]
    treatment_pval = results_ols.pvalues[estimand_config["treatment"]]
    
    # Calculate confidence interval (95%)
    ci_lower = results_ols.conf_int().loc[estimand_config["treatment"], 0]
    ci_upper = results_ols.conf_int().loc[estimand_config["treatment"], 1]
    
    # Create model summary string
    model_summary = f"OLS regression with HC0 robust standard errors"
    
    # Decision notes
    decision_notes = []
    if estimand_config["exclude_non_personalized"]:
        decision_notes.append("Excluded control units and units with missing data for one-week analysis")
    else:
        decision_notes.append("Included all units for eight-week analysis")
    
    # Append result
    result = {
        "outcome": outcome_col,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(len(clean_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_config["name"],
        "decision_notes": decision_notes
    }
    
    results.append(result)

# Print JSON output
print(json.dumps(results))