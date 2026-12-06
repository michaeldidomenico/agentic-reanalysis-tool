import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hc2
import json
from scipy import stats

# Read the data
df = pd.read_excel('/workspaces/agentic-coding-harness/projects/agentic-reanalysis-tool/examples/ai_work_option_b_30runs_v2/runs/run_0012/input/raw_data/hud_energy.xlsx')

# Create bedroom blocks as described in the plan
# Block 1: efficiency, studio, 1 bedroom
# Block 2: 2 bedroom  
# Block 3: 3 bedroom
# Block 4: 4, 5 bedroom
df['bedroom_block'] = df['bedrooms'].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4})

# Calculate average daily energy use for one week and eight week periods
# For one week: divide week1_kwh by 7
df['avg_daily_week1'] = df['week1_kwh'] / 7

# For eight week: divide week8_kwh by 56
df['avg_daily_week8'] = df['week8_kwh'] / 56

# Create block fixed effects (development by bedroom size group)
df['dev_bedroom_interaction'] = df['development'].astype(str) + '_' + df['bedroom_block'].astype(str)

# Define the two research questions
research_questions = [
    {
        'name': 'one_week',
        'outcome_var': 'avg_daily_week1',
        'exclusion_criteria': lambda x: x['valid_week1'] == 1,
        'estimand': 'Average intent-to-treat effect of receiving energy feedback letter on average daily energy use in one week'
    },
    {
        'name': 'eight_week', 
        'outcome_var': 'avg_daily_week8',
        'exclusion_criteria': lambda x: x['valid_week8'] == 1,
        'estimand': 'Average intent-to-treat effect of receiving energy feedback letters on average daily energy use in eight weeks'
    }
]

results = []

for rq in research_questions:
    # Filter data based on validity indicators
    filtered_df = df[rq['exclusion_criteria'](df)]
    
    # Prepare model variables
    y = filtered_df[rq['outcome_var']]
    treatment = filtered_df['treatment']
    baseline = filtered_df['baseline_kwh']
    block_vars = pd.get_dummies(filtered_df['dev_bedroom_interaction'], drop_first=True)
    
    # Combine all regressors
    X = pd.concat([treatment, baseline, block_vars], axis=1)
    
    # Remove rows with missing values in any model variable
    clean_data = pd.concat([y, treatment, baseline, block_vars], axis=1).dropna()
    y_clean = clean_data[y.name]
    X_clean = clean_data.drop(columns=[y.name])
    
    # Fit OLS model
    model = OLS(y_clean, X_clean)
    fitted_model = model.fit(cov_type='HC2')
    
    # Extract coefficient of interest (treatment effect)
    treatment_coef = fitted_model.params['treatment']
    treatment_se = fitted_model.bse['treatment']
    treatment_pval = fitted_model.pvalues['treatment']
    
    # Calculate 95% confidence interval
    ci_lower = treatment_coef - 1.96 * treatment_se
    ci_upper = treatment_coef + 1.96 * treatment_se
    
    # Create summary string
    model_summary = f"OLS regression with HC2 standard errors. Sample size: {len(y_clean)}"
    
    # Decision notes
    decision_notes = []
    if treatment_pval < 0.05:
        decision_notes.append("Statistically significant at 5% level")
    else:
        decision_notes.append("Not statistically significant at 5% level")
        
    # Add to results
    results.append({
        "outcome": rq['outcome_var'],
        "estimate": float(treatment_coef),
        "standard_error": float(treatment_se),
        "p_value": float(treatment_pval),
        "n_analytic": int(len(y_clean)),
        "confidence_interval": [float(ci_lower), float(ci_upper)],
        "model_summary": model_summary,
        "estimand": rq['estimand'],
        "decision_notes": decision_notes
    })

print(json.dumps(results))