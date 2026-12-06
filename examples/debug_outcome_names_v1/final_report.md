# Synthesis Report

## Overview

- **Project:** demo_project
- **Runs executed:** 10 (9 accepted, 1 rejected)
- **Acceptance rate:** 90.0%
- **LLM cost:** $0.0259

## Estimates by Canonical Outcome

### week1_kwh|none
- Display name: week1_kwh
- Source column: week1_kwh
- Transformation: none
- Run outcome names: week1_kwh
- Count: 8
- Mean: 10.0374
- Std: 8.3497
- Median: 12.9376

### week8_kwh|none
- Display name: week8_kwh
- Source column: week8_kwh
- Transformation: none
- Run outcome names: week8_kwh
- Count: 8
- Mean: 2.5193
- Std: 5.0188
- Median: -0.2063

### Unknown
- Display name: Unknown
- Source column: Unknown
- Transformation: none
- Run outcome names: Unknown
- Count: 2
- Mean: -0.0142
- Std: 0.1014
- Median: -0.0142

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 29 | {'Used week1_kwh as outcome variable': 1, 'Applied hard constraint: exclude control units for one-week analysis': 1, 'Applied hard constraint: exclude units with >75.0% missing data': 2, 'Used week8_kwh as outcome variable': 1, 'Applied hard constraint: include all units for eight-week analysis': 1, 'Analysis of one_week effect using OLS regression': 1, 'Outcome variable: week1_kwh': 1, 'Standard errors clustered at apartment level (not implemented here due to lack of clustering info)': 2, 'Model includes intercept and treatment indicator': 2, 'Analysis of eight_week effect using OLS regression': 1, 'Outcome variable: week8_kwh': 1, 'Model includes controls: development, bedrooms, sqft, occupants': 2, 'Sample size: 2554 observations': 2, 'Sample size: 2556 observations': 2, 'Sample size: 2554': 1, 'Covariates included: development, bedrooms, sqft, occupants, baseline_kwh': 4, 'Model uses robust standard errors (HC0)': 2, 'Sample size: 2556': 1, 'Excluded 3452 units due to missing data.': 1, 'Only treatment units analyzed (treatment=1).': 2, 'Model includes development, bedrooms, sqft, occupants, and baseline_kwh as controls.': 2, 'Units with missing data for week8_kwh were excluded.': 1, 'Used OLS regression with robust standard errors (HC0) to estimate treatment effect.': 2, 'Excluded observations with missing week1_kwh data.': 1, 'Included covariates: development, bedrooms, sqft, occupants, baseline_kwh.': 2, 'Model includes an intercept term.': 2, 'Excluded observations with missing week8_kwh data.': 1, 'Excluded non-personalized letters (control units)': 1, 'Excluded control units with missing data': 1} |

## Rejection Reasons

- Code execution failed: Traceback (most recent call last):
  File "/home/vscode/.local/lib/python3.14/site-packages/pandas/core/indexes/base.py", line 3816, in get_loc
    return self._engine.get_loc(casted_key)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "pandas/_libs/index.pyx", line 172, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 180, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 671, in pandas._libs.index.StringObjectEngine._check_type
Ke