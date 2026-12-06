import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json
import statsmodels.api as sm

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0001/input/raw_data/hud_energy_dfs.csv')

# Define the estimands
estimands = [
    {
        "name": "one_week",
        "outcome": "week1_kwh",
        "treatment": "treatment",
        "covariates": ["development", "bedrooms", "sqft", "occupants", "baseline_kwh"],
        "exclude_missing_threshold": 0.75,
        "exclude_non_personalized": True,
        "exclude_control": True
    },
    {
        "name": "eight_week",
        "outcome": "week8_kwh",
        "treatment": "treatment",
        "covariates": ["development", "bedrooms", "sqft", "occupants", "baseline_kwh"],
        "exclude_missing_threshold": 0.75,
        "exclude_non_personalized": True,
        "exclude_control": False
    }
]

results = []

for estimand in estimands:
    # Create a copy of the dataframe for this analysis
    df_analysis = df.copy()
    
    # Apply exclusions based on missing data
    outcome_col = estimand["outcome"]
    missing_rate = df_analysis[outcome_col].isnull().sum() / len(df_analysis)
    
    if missing_rate > estimand["exclude_missing_threshold"]:
        raise ValueError(f"Missing data rate ({missing_rate:.2f}) exceeds threshold ({estimand['exclude_missing_threshold']}) for {outcome_col}")
    
    # Drop rows with missing outcome values
    df_analysis = df_analysis.dropna(subset=[outcome_col])
    
    # Exclude non-personalized letters (treatment == 0) if needed
    if estimand["exclude_non_personalized"]:
        df_analysis = df_analysis[df_analysis[estimand["treatment"]] == 1]
        
    # Exclude control units if needed
    if estimand["exclude_control"]:
        df_analysis = df_analysis[df_analysis[estimand["treatment"]] == 1]
    
    # Prepare model variables
    y = df_analysis[outcome_col]
    X = df_analysis[[estimand["treatment"]] + estimand["covariates"]]
    
    # Add constant term
    X = sm.add_constant(X)
    
    # Drop rows with any missing values in model variables
    model_data = pd.concat([y, X], axis=1).dropna()
    y_model = model_data[y.name]
    X_model = model_data[X.columns]
    
    # Fit OLS model
    model = OLS(y_model, X_model)
    results_model = model.fit(cov_type='HC0')
    
    # Extract coefficient of interest
    treatment_coef = results_model.params[estimand["treatment"]]
    treatment_se = results_model.bse[estimand["treatment"]]
    treatment_pval = results_model.pvalues[estimand["treatment"]]
    
    # Calculate 95% confidence interval
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Create result dictionary
    result = {
        "outcome": outcome_col,
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(len(model_data)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": str(results_model.summary()),
        "estimand": estimand["name"],
        "decision_notes": [
            f"Used {outcome_col} as outcome variable",
            f"Excluded {len(df) - len(model_data)} observations due to missing data"
        ]
    }
    
    results.append(result)

# Print results as JSON
print(json.dumps(results))