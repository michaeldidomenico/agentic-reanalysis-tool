# Synthesis Report

## Overview

- **Project:** demo_project_option_b
- **Runs executed:** 30 (17 accepted, 13 rejected)
- **Acceptance rate:** 56.7%
- **LLM cost:** $0.0835

## Estimates by Estimand

### week1_kwh
- Count: 16
- Mean: 0.1974
- Std: 1.0841
- Median: -0.1278

### week8_kwh
- Count: 16
- Mean: 0.2312
- Std: 0.8263
- Median: -0.0044

### Unknown
- Count: 2
- Mean: -0.0111
- Std: 0.0110
- Median: -0.0111

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 56 | {'Model includes 27 block fixed effects': 2, 'Estimand: Average daily energy use reduction in one week': 3, 'No multiple comparison adjustments applied': 2, 'Estimand: Average daily energy use reduction in eight weeks': 3, 'Analytic sample includes 2981 units with valid week1_kwh data': 1, 'Model includes treatment indicator, baseline kWh, and block fixed effects': 4, 'Standard errors are heteroskedasticity-robust (HC2)': 4, 'Analytic sample includes 3029 units with valid week8_kwh data': 1, 'Model includes treatment indicator and baseline energy use as covariates': 2, 'Block fixed effects (development x bedroom block) are implicitly captured through the data structure': 2, 'Model includes treatment variable treatment, baseline energy use baseline_kwh, and missing baseline indicator valid_week1': 1, "Block fixed effects included for ['development', 'bedroom_block']": 2, 'Missing data handled by complete-case analysis': 2, 'Model includes treatment variable treatment, baseline energy use baseline_kwh, and missing baseline indicator valid_week8': 1, 'Model includes treatment indicator, baseline energy use, and block fixed effects': 8, 'Block fixed effects: 28 dummy variables': 2, 'Model uses HC2 robust standard errors': 2, 'Includes baseline energy use as covariate': 2, 'Controls for development and bedroom block fixed effects': 2, 'Treatment effect estimated via intent-to-treat': 2, 'Used complete case analysis for each outcome period': 2, 'Applied heteroskedasticity-robust (HC2) standard errors': 2, 'Model includes 2 block fixed effects': 2, 'Missing data dropped from analysis': 2, 'Using heteroskedasticity-robust (HC2) standard errors': 2, 'Sample size: 2981': 1, 'Using HC2 robust standard errors': 4, 'Model includes intercept, treatment indicator, and baseline energy use': 2, 'Sample size: 3029': 1, 'Sample size: 2981 units': 3, 'Block fixed effects created from development x bedroom block combinations': 2, 'Sample size: 3029 units': 3, 'Sample size: 2837': 1, 'Outcome variable: average daily energy use (one week)': 1, 'Model includes: treatment indicator, baseline kWh, missing baseline indicator, block fixed effects': 2, 'Sample size: 2890': 1, 'Outcome variable: average daily energy use (eight weeks)': 1, 'Sample size: 2837 observations': 1, 'Outcome variable: week1_kwh': 1, 'Block fixed effects included: development x bedroom_block combinations': 2, 'Sample size: 2890 observations': 1, 'Outcome variable: week8_kwh': 1, 'Analytic sample size: 2981': 1, 'Outcome variable: average daily energy use (week 1)': 1, 'Analytic sample size: 3029': 1, 'Outcome variable: average daily energy use (week 8)': 1, 'Analytic sample size: 2981 units': 1, 'Block fixed effects included (development x bedroom group)': 2, 'Baseline energy use included as covariate': 2, 'Robust (HC2) standard errors used': 2, 'Analytic sample size: 3029 units': 1, 'Model includes baseline energy use as covariate': 2, 'Robust standard errors (HC2) used': 2, 'Model includes treatment indicator, baseline kWh, and development by bedroom block fixed effects': 2, 'Using average daily energy use (one week) as outcome variable': 1, 'Using average daily energy use (eight weeks) as outcome variable': 1} |

## Rejection Reasons

- Code execution failed: Traceback (most recent call last):
  File "/home/vscode/.local/lib/python3.14/site-packages/pandas/core/indexes/base.py", line 3816, in get_loc
    return self._engine.get_loc(casted_key)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "pandas/_libs/index.pyx", line 172, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 180, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 671, in pandas._libs.index.StringObjectEngine._check_type
Ke
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_kwh_week1, avg_daily_kwh_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: week1_avg_daily, week8_avg_daily. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_kwh_week1, avg_daily_kwh_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_kwh_week1, avg_daily_kwh_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Code execution failed: Traceback (most recent call last):
  File "/home/vscode/.local/lib/python3.14/site-packages/pandas/core/indexes/base.py", line 3816, in get_loc
    return self._engine.get_loc(casted_key)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "pandas/_libs/index.pyx", line 172, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 201, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/hashtable_class_helper.pxi", line 7726, in pandas._libs.hashtable.PyObjectHas
- Invalid outcome column(s) after retry: avg_daily_energy_week1, avg_daily_energy_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh