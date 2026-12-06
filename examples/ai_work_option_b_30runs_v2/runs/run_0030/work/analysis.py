import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0030/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
def create_bedroom_blocks(row):
    if row['bedrooms'] in [1, 2]:  # efficiency, studio, 1 bedroom
        return 1
    elif row['bedrooms'] == 3:  # 2 bedroom
        return 2
    elif row['bedrooms'] == 4:  # 3 bedroom
        return 3
    else:  # 4 or 5 bedroom
        return 4

df['bedroom_block'] = df.apply(create_bedroom_blocks, axis=1)

# Prepare data for analysis
# For one-week analysis
df_week1 = df.dropna(subset=['week1_kwh', 'treatment', 'baseline_kwh'])
df_week1['avg_daily_kwh'] = df_week1['week1_kwh'] / 7  # Convert weekly to daily

# For eight-week analysis
df_week8 = df.dropna(subset=['week8_kwh', 'treatment', 'baseline_kwh'])
df_week8['avg_daily_kwh'] = df_week8['week8_kwh'] / 56  # Convert 8-week to daily

# Create block fixed effects (development * bedroom_block)
df_week1['block'] = df_week1['development'].astype(str) + '_' + df_week1['bedroom_block'].astype(str)
df_week8['block'] = df_week8['development'].astype(str) + '_' + df_week8['bedroom_block'].astype(str)

# Function to run regression and return results
def run_regression(df, outcome_col, estimand_name):
    # Prepare variables
    y = df[outcome_col]
    X = df[['treatment', 'baseline_kwh']]
    
    # Add block fixed effects
    blocks = pd.get_dummies(df['block'], drop_first=True)
    X = pd.concat([X, blocks], axis=1)
    
    # Drop rows with missing values in any variable
    clean_data = pd.concat([y, X], axis=1).dropna()
    y_clean = clean_data[y.name]
    X_clean = clean_data[X.columns]
    
    # Run OLS
    model = OLS(y_clean, X_clean)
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
        model_summary = f"OLS with HC2 standard errors. N={len(y_clean)}"
        
        # Decision notes
        decision_notes = []
        if abs(estimate) > 0.025:  # 2.5% effect size threshold
            decision_notes.append("Effect size exceeds minimum cost-effective threshold of 2.5%")
        if p_value < 0.05:
            decision_notes.append("Statistically significant at 5% level")
        else:
            decision_notes.append("Not statistically significant at 5% level")
            
        return {
            "outcome": outcome_col,
            "estimate": float(estimate),
            "standard_error": float(std_err),
            "p_value": float(p_value),
            "n_analytic": int(len(y_clean)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": estimand_name,
            "decision_notes": decision_notes
        }
    else:
        return None

# Run regressions for both outcomes
results = []

# One week outcome
result_week1 = run_regression(df_week1, 'avg_daily_kwh', 'Average daily energy use reduction in one week')
if result_week1:
    results.append(result_week1)

# Eight week outcome
result_week8 = run_regression(df_week8, 'avg_daily_kwh', 'Average daily energy use reduction in eight weeks')
if result_week8:
    results.append(result_week8)

# Print JSON output
print(json.dumps(results, indent=2))