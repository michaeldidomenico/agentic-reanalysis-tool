import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs/runs/run_0012/input/raw_data/hud_energy.xlsx')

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

# Define function to run regression and return results
def run_regression(y_col, x_col='treatment', block_cols=['development', 'bedroom_block']):
    # Prepare data
    data = df[[y_col, x_col] + block_cols].copy()
    
    # Drop rows with missing values in outcome or treatment
    data = data.dropna(subset=[y_col, x_col])
    
    # Create dummy variables for blocks
    block_dummies = pd.get_dummies(data[block_cols], drop_first=True)
    
    # Prepare X matrix
    X = pd.concat([data[x_col], block_dummies], axis=1)
    y = data[y_col]
    
    # Run OLS
    model = OLS(y, X)
    results = model.fit(cov_type='HC2')
    
    # Extract results
    estimate = results.params[x_col]
    std_err = results.bse[x_col]
    p_value = results.pvalues[x_col]
    conf_int = results.conf_int().loc[x_col]
    
    # Calculate 95% CI
    ci_lower = conf_int[0]
    ci_upper = conf_int[1]
    
    # Count observations
    n_obs = len(y)
    
    # Create model summary string
    model_summary = f"OLS with HC2 standard errors, {len(block_dummies.columns)} block dummies"
    
    # Decision notes
    decision_notes = [
        f"Model includes {len(block_dummies.columns)} block fixed effects",
        "Missing data dropped from analysis",
        "Using heteroskedasticity-robust (HC2) standard errors"
    ]
    
    return {
        "outcome": y_col,
        "estimate": float(estimate),
        "standard_error": float(std_err),
        "p_value": float(p_value),
        "n_analytic": int(n_obs),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": f"Average ITT effect on {y_col}",
        "decision_notes": decision_notes
    }

# Run analyses for both outcomes
results = []

# One week analysis
week1_results = run_regression('week1_kwh')
week1_results["estimand"] = "Average ITT effect on one-week energy use"
results.append(week1_results)

# Eight week analysis
week8_results = run_regression('week8_kwh')
week8_results["estimand"] = "Average ITT effect on eight-week energy use"
results.append(week8_results)

# Print results as JSON
print(json.dumps(results, indent=2))