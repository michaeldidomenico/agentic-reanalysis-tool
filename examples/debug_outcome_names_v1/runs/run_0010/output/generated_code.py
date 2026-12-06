import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc0
import json

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0010/input/raw_data/hud_energy_dfs.csv')

# Define the model formula components
covariates = ['development', 'bedrooms', 'sqft', 'occupants', 'baseline_kwh']

# Function to compute regression results
def run_regression(data, outcome_var, treatment_var, covariates):
    # Prepare data by dropping missing values
    vars_to_check = [outcome_var, treatment_var] + covariates
    clean_data = data.dropna(subset=vars_to_check)
    
    # Create the model matrix
    X = clean_data[covariates]
    X = X.assign(constant=1)  # Add intercept
    y = clean_data[outcome_var]
    treatment = clean_data[treatment_var]
    
    # Run regression
    model = OLS(y, X)
    results = model.fit(cov_type='HC0')
    
    # Extract coefficient for treatment
    coef = results.params[treatment_var]
    se = results.bse[treatment_var]
    p_value = results.pvalues[treatment_var]
    
    # Confidence interval
    ci_lower = results.conf_int().loc[treatment_var, 0]
    ci_upper = results.conf_int().loc[treatment_var, 1]
    
    # Number of observations
    n_obs = len(clean_data)
    
    # Model summary
    model_summary = f"OLS regression with {len(covariates)} covariates"
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Difference in means for {outcome_var}",
        "decision_notes": []
    }

# Analysis 1: One-week outcome
# Exclusion criteria: 
# - Exclude units with missing data for more than 75% of the outcome period
# - Exclude units sent non-personalized letters (control units with missing data)

one_week_results = []
clean_df_week1 = df.copy()

# Apply hard constraint: exclude control units with missing week1_kwh
control_missing_week1 = (clean_df_week1['treatment'] == 0) & (clean_df_week1['week1_kwh'].isna())
clean_df_week1 = clean_df_week1[~control_missing_week1]

# Apply hard constraint: exclude units with missing data for more than 75% of week1
# Since we're analyzing weekly data, we interpret this as excluding any unit with missing week1_kwh
clean_df_week1 = clean_df_week1.dropna(subset=['week1_kwh'])

# Run regression for one week
result_one_week = run_regression(clean_df_week1, 'week1_kwh', 'treatment', covariates)
result_one_week["estimand"] = "Effect of personalized letter on one-week energy use"
one_week_results.append(result_one_week)

# Analysis 2: Eight-week outcome
# Exclusion criteria:
# - Exclude units with missing data for more than 75% of the outcome period  
# - Exclude units sent more than two non-personalized letters (control units with missing data for more than two periods)
# Assuming we don't have explicit information about number of letters sent, 
# we'll use the same exclusion logic as above

eight_week_results = []
clean_df_week8 = df.copy()

# Apply hard constraint: exclude control units with missing week8_kwh
control_missing_week8 = (clean_df_week8['treatment'] == 0) & (clean_df_week8['week8_kwh'].isna())
clean_df_week8 = clean_df_week8[~control_missing_week8]

# Apply hard constraint: exclude units with missing data for more than 75% of week8
# Again, we interpret this as excluding any unit with missing week8_kwh
clean_df_week8 = clean_df_week8.dropna(subset=['week8_kwh'])

# Run regression for eight weeks
result_eight_week = run_regression(clean_df_week8, 'week8_kwh', 'treatment', covariates)
result_eight_week["estimand"] = "Effect of personalized letters on eight-week energy use"
eight_week_results.append(result_eight_week)

# Combine all results
all_results = one_week_results + eight_week_results

# Output results as JSON
print(json.dumps(all_results, indent=2))