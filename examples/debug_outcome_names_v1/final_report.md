# Synthesis Report

## Overview

- **Project:** demo_project
- **Runs executed:** 10 (8 accepted, 2 rejected)
- **Acceptance rate:** 80.0%
- **LLM cost:** $0.0335

## Estimates by Canonical Outcome

### week1_kwh|none
- Display name: week1_kwh
- Source column: week1_kwh
- Transformation: none
- Run outcome names: week1_kwh
- Count: 7
- Mean: 14.6339
- Std: 6.8733
- Median: 17.8525

### week8_kwh|none
- Display name: week8_kwh
- Source column: week8_kwh
- Transformation: none
- Run outcome names: week8_kwh
- Count: 7
- Mean: 9.9787
- Std: 7.0838
- Median: 14.2002

### Unknown
- Display name: Unknown
- Source column: Unknown
- Transformation: none
- Run outcome names: Unknown
- Count: 2
- Mean: -0.1126
- Std: 0.0937
- Median: -0.1126

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 24 | {'Used week1_kwh as outcome variable': 1, 'Excluded 3452 observations due to missing data': 1, 'Used week8_kwh as outcome variable': 1, 'Excluded 3484 observations due to missing data': 1, 'Using OLS regression with HC0 robust standard errors': 2, 'Outcome variable: week1_kwh': 1, 'Treatment variable: treatment': 2, 'Outcome variable: week8_kwh': 1, 'Used HC0 robust standard errors.': 2, 'Excluded control units (treatment=0) as per hard constraint.': 2, 'Only included units with valid_week1=1.': 1, 'Only included units with valid_week8=1.': 1, 'Used OLS with HC0 robust standard errors': 2, 'Excluded control units (treatment=0) and invalid week1 records': 1, 'Model includes intercept and treatment indicator': 2, 'Excluded control units (treatment=0) and invalid week8 records': 1, 'Excluded control units and units with missing data for one-week analysis': 1, 'Included all units for eight-week analysis': 1, 'Only units with personalized letters (treatment=1) and valid week1 data were included.': 1, 'Units with more than 75% missing data for week1_kwh were excluded.': 1, 'Only units with personalized letters (treatment=1) and valid week8 data were included.': 1, 'Units with more than 75% missing data for week8_kwh were excluded.': 1, 'Excluded control units and non-personalized letters': 1, 'Included all units for 8-week analysis': 1} |

## Rejection Reasons

- Code execution failed: Traceback (most recent call last):
  File "/home/vscode/.local/lib/python3.14/site-packages/pandas/core/indexes/base.py", line 3816, in get_loc
    return self._engine.get_loc(casted_key)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "pandas/_libs/index.pyx", line 172, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 201, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/hashtable_class_helper.pxi", line 7726, in pandas._libs.hashtable.PyObjectHas
- Code execution failed: Traceback (most recent call last):
  File "/home/vscode/.local/lib/python3.14/site-packages/pandas/core/indexes/base.py", line 3816, in get_loc
    return self._engine.get_loc(casted_key)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "pandas/_libs/index.pyx", line 172, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 201, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/hashtable_class_helper.pxi", line 7726, in pandas._libs.hashtable.PyObjectHas