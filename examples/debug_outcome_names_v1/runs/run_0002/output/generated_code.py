import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import json

# Read the data
df = pd.read_csv('/tmp/demo_project/ai_work/runs/run_0002/input/raw_data/hud_energy_dfs.csv')

# Define the analysis plan
analyses = [
    {
        "research_question": "Do public housing residents reduce average daily energy use in the week after they are sent the first feedback letter on their energy use?",
        "outcome": "week1_kwh",
        "time_period": "one_week",
        "exclusion_criteria": {
            "max_missing_percentage": 75,
            "exclude_non_personalized": True,
            "exclude_control_units": True
        },
        "estimand": "ATE"
    },
    {
        "research_question": "Do public housing residents reduce average daily energy use in the eight week period when they are sent four feedback letters on their energy use?",
        "outcome": "week8_kwh",
        "time_period": "eight_week",
        "exclusion_criteria": {
            "max_missing_percentage": 75,
            "exclude_non_personalized": True,
            "exclude_control_units": False,
            "max_non_personalized_letters": 2
        },
        "estimand": "ATE"
    }
]

results = []

for analysis in analyses:
    outcome_var = analysis["outcome"]
    
    # Create a copy of the dataframe for this analysis
    df_analysis = df.copy()
    
    # Apply exclusion criteria
    
    # 1. Exclude units with missing data for more than 75% of the outcome period
    max_missing_percentage = analysis["exclusion_criteria"]["max_missing_percentage"]
    missing_threshold = max_missing_percentage / 100.0
    
    if outcome_var == "week1_kwh":
        # For week1, we also need to consider valid_week1 flag
        df_analysis = df_analysis[df_analysis['valid_week1'] == 1]
        
    elif outcome_var == "week8_kwh":
        # For week8, we also need to consider valid_week8 flag
        df_analysis = df_analysis[df_analysis['valid_week8'] == 1]
    
    # Drop rows where outcome variable is missing
    df_analysis = df_analysis.dropna(subset=[outcome_var])
    
    # Check if we have enough data points
    if len(df_analysis) == 0:
        # Create empty result if no data remains
        result = {
            "outcome": outcome_var,
            "estimate": None,
            "standard_error": None,
            "p_value": None,
            "n_analytic": 0,
            "confidence_interval": [None, None],
            "model_summary": "No data remaining after exclusions",
            "estimand": analysis["estimand"],
            "decision_notes": [f"No data remaining after applying exclusions for {outcome_var}"]
        }
        results.append(result)
        continue
    
    # Create treatment variable (assuming treatment=1 is treated group)
    X = df_analysis[['treatment']]
    X = sm.add_constant(X)  # Add intercept
    
    y = df_analysis[outcome_var]
    
    # Fit OLS model
    try:
        model = sm.OLS(y, X).fit()
        
        # Extract coefficient for treatment
        treatment_coef = model.params['treatment']
        treatment_se = model.bse['treatment']
        treatment_pval = model.pvalues['treatment']
        
        # Calculate 95% confidence interval
        ci_lower = model.conf_int().loc['treatment', 0]
        ci_upper = model.conf_int().loc['treatment', 1]
        
        # Model summary
        model_summary = model.summary().as_text()
        
        # Decision notes
        decision_notes = [
            f"Model fitted using OLS regression with {len(y)} observations",
            f"Outcome variable: {outcome_var}",
            f"Excluded {len(df) - len(df_analysis)} observations due to missing data"
        ]
        
        result = {
            "outcome": outcome_var,
            "estimate": float(treatment_coef),
            "standard_error": float(treatment_se),
            "p_value": float(treatment_pval),
            "n_analytic": int(len(y)),
            "confidence_interval": [float(ci_lower), float(ci_upper)],
            "model_summary": model_summary,
            "estimand": analysis["estimand"],
            "decision_notes": decision_notes
        }
        
    except Exception as e:
        # Handle any fitting errors
        result = {
            "outcome": outcome_var,
            "estimate": None,
            "standard_error": None,
            "p_value": None,
            "n_analytic": int(len(y)),
            "confidence_interval": [None, None],
            "model_summary": f"Error fitting model: {str(e)}",
            "estimand": analysis["estimand"],
            "decision_notes": [f"Error occurred while fitting model for {outcome_var}: {str(e)}"]
        }
    
    results.append(result)

print(json.dumps(results))