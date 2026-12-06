import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json

# Read data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0002/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as specified in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, or 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Create block identifier (development x bedroom_block)
df['block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the outcome periods
# Baseline: August 1 - August 14 (14 days)
# One week: August 22 - August 28 (7 days)
# Eight week: August 22 - October 16 (56 days)

# For the analysis, we'll use the available data and apply the exclusion criteria
# First, handle missing data for outcome variables
# For week1_kwh and week8_kwh, we need to filter out units with >75% missing data

# Create indicators for valid data
df['valid_week1_bool'] = df['valid_week1'] == 1
df['valid_week8_bool'] = df['valid_week8'] == 1

# Filter data for one-week analysis (at least 75% of 7 days = 5.25 days valid)
min_valid_week1 = 5.25  # 75% of 7 days
df_week1 = df[df['valid_week1_bool'].sum() >= min_valid_week1]

# Filter data for eight-week analysis (at least 75% of 56 days = 42 days valid)
min_valid_week8 = 42  # 75% of 56 days
df_week8 = df[df['valid_week8_bool'].sum() >= min_valid_week8]

# Function to run regression analysis
def run_regression(df_subset, outcome_var, estimand_name):
    # Prepare variables
    y = df_subset[outcome_var]
    treatment = df_subset['treatment']
    baseline = df_subset['baseline_kwh']
    
    # Create block fixed effects
    blocks = pd.get_dummies(df_subset['block'], prefix='block')
    
    # Combine all regressors
    X = pd.concat([pd.DataFrame({'treatment': treatment}), 
                   pd.DataFrame({'baseline': baseline}), 
                   blocks], axis=1)
    
    # Remove any rows with missing values in model variables
    clean_df = pd.concat([y, treatment, baseline, df_subset['block']], axis=1).dropna()
    
    # Reconstruct X matrix with clean data
    y_clean = clean_df[outcome_var]
    treatment_clean = clean_df['treatment']
    baseline_clean = clean_df['baseline_kwh']
    blocks_clean = pd.get_dummies(clean_df['block'], prefix='block')
    X_clean = pd.concat([pd.DataFrame({'treatment': treatment_clean}), 
                         pd.DataFrame({'baseline': baseline_clean}), 
                         blocks_clean], axis=1)
    
    # Run regression
    model = OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest
    coef_estimate = results.params['treatment']
    se = results.bse['treatment']
    p_value = results.pvalues['treatment']
    
    # Confidence interval (95%)
    ci_lower = results.conf_int().loc['treatment', 0]
    ci_upper = results.conf_int().loc['treatment', 1]
    
    # Number of observations
    n_obs = len(y_clean)
    
    # Model summary
    model_summary = f"OLS regression with HC2 standard errors\nDependent variable: {outcome_var}\nTreatment effect: {coef_estimate:.4f} (SE: {se:.4f})"
    
    # Decision notes
    decision_notes = [
        f"Used {n_obs} observations",
        "Applied 75% missing data threshold",
        "Included baseline energy use as covariate",
        "Included block fixed effects (development x bedroom size)"
    ]
    
    return {
        "outcome": outcome_var,
        "estimate": float(coef_estimate),
        "standard_error": float(se),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": estimand_name,
        "decision_notes": decision_notes
    }

# Run analyses
results = []

# One-week outcome analysis
if len(df_week1) > 0:
    result_week1 = run_regression(df_week1, 'week1_kwh', 'Average daily energy use reduction in one week')
    results.append(result_week1)

# Eight-week outcome analysis  
if len(df_week8) > 0:
    result_week8 = run_regression(df_week8, 'week8_kwh', 'Average daily energy use reduction in eight weeks')
    results.append(result_week8)

# Output JSON
print(json.dumps(results, indent=2))