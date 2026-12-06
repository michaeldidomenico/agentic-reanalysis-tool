import pandas as pd
import numpy as np
import statsmodels.api as sm
import json

# Read the data
data_path = "/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0011/input/raw_data/hud_energy.xlsx"
df = pd.read_excel(data_path)

# Create bedroom blocks as described in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:
        return 2
    elif row['bedrooms'] == 4:
        return 3
    else:  # 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Define outcome periods
# One week: August 22 - August 28, 2018 (7 days)
# Eight week: August 22 - October 16, 2018 (56 days)

# Calculate average daily energy use
df['avg_daily_week1'] = df['week1_kwh'] / 7
df['avg_daily_week8'] = df['week8_kwh'] / 56

# Prepare for analysis
# For one-week outcome: drop rows where avg_daily_week1 is missing
# For eight-week outcome: drop rows where avg_daily_week8 is missing

# Create block fixed effects variables
df['dev_bedroom_block'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(outcome_var, outcome_name, df_subset):
    # Prepare data
    y = df_subset[outcome_var]
    X = df_subset[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    blocks = pd.get_dummies(df_subset['dev_bedroom_block'], prefix='block')
    X = pd.concat([X, blocks], axis=1)
    
    # Drop rows with missing values in any of the variables
    clean_data = pd.concat([y, X], axis=1).dropna()
    
    y_clean = clean_data[outcome_var]
    X_clean = clean_data.drop(columns=[outcome_var])
    
    # Add constant
    X_clean = sm.add_constant(X_clean)
    
    # Fit OLS model
    model = sm.OLS(y_clean, X_clean)
    results = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment)
    coef_name = 'treatment'
    if coef_name in results.params.index:
        estimate = results.params[coef_name]
        std_err = results.bse[coef_name]
        p_value = results.pvalues[coef_name]
        conf_int = results.conf_int().loc[coef_name]
        
        # Calculate 95% CI
        ci_lower = conf_int[0]
        ci_upper = conf_int[1]
        
        # Model summary
        model_summary = f"OLS regression with HC2 standard errors. R-squared: {results.rsquared:.4f}"
        
        return {
            "outcome": outcome_var,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(len(clean_data)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": f"Average intent-to-treat effect on {outcome_name}",
            "decision_notes": [
                f"Using {len(clean_data)} units for {outcome_name} analysis",
                "Block fixed effects included (development x bedroom block)",
                "HC2 robust standard errors used"
            ]
        }
    else:
        return None

# Run regressions for both outcomes
results = []

# One week outcome
week1_results = run_regression('avg_daily_week1', 'average daily energy use (one week)', df)
if week1_results:
    results.append(week1_results)

# Eight week outcome  
week8_results = run_regression('avg_daily_week8', 'average daily energy use (eight weeks)', df)
if week8_results:
    results.append(week8_results)

# Output results as JSON
print(json.dumps(results, indent=2))