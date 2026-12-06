# Synthesis Report

## Overview

- **Project:** demo_project_option_b
- **Runs executed:** 30 (30 accepted, 0 rejected)
- **Acceptance rate:** 100.0%
- **LLM cost:** $0.0518

## Estimates by Estimand

### week1_kwh
- Count: 17
- Mean: -0.1137
- Std: 0.0766
- Median: -0.1630

### week8_kwh
- Count: 17
- Mean: 0.0081
- Std: 0.0356
- Median: -0.0130

### avg_daily_week1
- Count: 8
- Mean: -0.0215
- Std: 0.0086
- Median: -0.0227

### avg_daily_week8
- Count: 8
- Mean: 0.0001
- Std: 0.0008
- Median: -0.0001

### avg_daily_energy
- Count: 4
- Mean: -0.0504
- Std: 0.0654
- Median: -0.0184

### avg_daily_kwh
- Count: 6
- Mean: 0.0248
- Std: 0.0349
- Median: 0.0045

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 80 | {'Estimand: Average daily energy use reduction in one week': 3, 'Model includes treatment indicator, baseline energy use, and block fixed effects': 10, 'Standard errors are heteroskedasticity-robust (HC2)': 8, 'Estimand: Average daily energy use reduction in eight weeks': 3, 'Outcome variable: week1_kwh': 1, 'Sample size: 2981': 2, 'Block fixed effects: development x bedroom_block': 2, 'Robust standard errors (HC2) used': 2, 'Outcome variable: week8_kwh': 1, 'Sample size: 3029': 2, 'Using week1_kwh as outcome variable': 2, 'Estimand: one_week': 1, 'Model includes treatment indicator, baseline kWh, and block fixed effects': 6, 'Missing data handled by excluding observations with missing values in model variables': 2, 'Using week8_kwh as outcome variable': 2, 'Estimand: eight_week': 1, 'Using standard OLS with HC2 robust standard errors': 4, 'Model includes 28 block fixed effects': 4, 'Dropped observations with missing outcome values': 2, 'Model uses 2981 observations': 1, 'Standard errors are heteroskedasticity robust (HC2)': 2, 'Block fixed effects are not explicitly included in this simplified implementation': 2, 'Model uses 3029 observations': 1, 'Missing data excluded via listwise deletion': 2, 'Sample size: 2981 observations': 2, 'Block fixed effects included': 2, 'HC2 robust standard errors used': 2, 'Sample size: 3029 observations': 2, 'Used HC2 robust standard errors': 6, 'Regression includes block fixed effects for development and bedroom group combinations': 2, 'Model includes baseline energy use as covariate': 2, 'Block fixed effects: 28 categories': 2, 'Estimate represents average intent-to-treat effect on avg_daily_week1': 1, 'Model includes block fixed effects and baseline energy use as covariate': 2, 'Estimate represents average intent-to-treat effect on avg_daily_week8': 1, 'Using HC2 robust standard errors': 4, 'Model includes treatment indicator and baseline energy use as covariates': 2, 'Block fixed effects implicitly included through development and bedroom block combinations': 2, 'Not statistically significant at 5% level': 6, 'Used HC2 robust standard errors as specified': 4, 'Included block fixed effects (development x bedroom group)': 4, 'Included baseline energy use as covariate': 4, 'Model includes: treatment, baseline_kwh, development, bedroom_block, missing_baseline': 2, 'Missing data handled by listwise deletion': 2, 'Analytic sample size: 2981': 1, 'Estimand: Average daily energy use reduction in the week after receiving the first feedback letter': 1, 'Analytic sample size: 3029': 1, 'Estimand: Average daily energy use reduction over eight weeks after receiving four feedback letters': 1, 'Used week1_kwh as outcome variable': 1, 'Included treatment indicator and baseline energy use as covariates': 2, 'Added block fixed effects (development by bedroom size group)': 2, 'Sample excludes units with missing values in any model variables': 2, 'Used week8_kwh as outcome variable': 1, 'Used HC2 robust standard errors as specified.': 2, 'Included block fixed effects (development x bedroom group).': 2, 'Included baseline energy use and missing baseline indicator as covariates.': 2, 'Excluded observations with missing outcome or treatment variables.': 2, 'Effect size exceeds 2.5% threshold': 1, 'Effect size below 2.5% threshold': 1, 'Model includes treatment indicator, baseline energy use, missing baseline indicator, and development-bedroom block combinations': 2, 'Model includes treatment indicator, baseline energy use, and development by bedroom block fixed effects': 2, 'Used average daily energy use for one-week outcome period': 1, 'Used heteroskedasticity-robust (HC2) standard errors': 2, 'Excluded units with missing week1_kwh data': 1, 'Used average daily energy use for eight-week outcome period': 1, 'Excluded units with missing week8_kwh data': 1, 'Analysis excludes observations with missing outcome data': 2, 'No explicit missing baseline indicator in data, assumed all baseline data valid': 2, 'Treatment effect estimated as average intent-to-treat effect': 2, 'Estimate represents average intent-to-treat effect of receiving energy feedback letter(s)': 2, 'Model includes block fixed effects (development x bedroom size group)': 2, 'Heteroskedasticity-robust standard errors (HC2) used': 2, 'Block fixed effects included for development x bedroom group combinations': 2, 'Baseline energy use included as covariate': 2, 'Regression using 2981 observations': 1, 'Using heteroskedasticity-robust (HC2) standard errors': 2, 'Regression using 3029 observations': 1, 'Model includes treatment indicator, baseline energy use, and block fixed effects.': 2, 'Sample size: 2981 observations.': 1, 'Sample size: 3029 observations.': 1} |

## Rejection Reasons

No rejection reasons.