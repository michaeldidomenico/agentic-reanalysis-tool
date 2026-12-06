# Synthesis Report

## Overview

- **Project:** demo_project
- **Runs executed:** 3 (2 accepted, 1 rejected)
- **Acceptance rate:** 66.7%
- **LLM cost:** $0.0083

## Estimates by Canonical Outcome

### week1_kwh|none
- Display name: week1_kwh
- Source column: week1_kwh
- Transformation: none
- Run outcome names: week1_kwh
- Count: 2
- Mean: 0.0419
- Std: 0.0606
- Median: 0.0419

### week8_kwh|none
- Display name: week8_kwh
- Source column: week8_kwh
- Transformation: none
- Run outcome names: week8_kwh
- Count: 2
- Mean: -0.1602
- Std: 0.0461
- Median: -0.1602

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 10 | {'Used valid_week1 indicator to filter for one-week analysis': 1, 'Excluded units with missing data >75%': 2, 'Included development, bedrooms, sqft, occupants, baseline_kwh as controls': 2, 'Used valid_week8 indicator to filter for eight-week analysis': 1, 'Model fitted using OLS regression with 2554 observations': 1, 'Outcome variable: week1_kwh': 1, 'Excluded 2169 observations due to missing data': 1, 'Model fitted using OLS regression with 2556 observations': 1, 'Outcome variable: week8_kwh': 1, 'Excluded 2167 observations due to missing data': 1} |

## Rejection Reasons

- Code execution failed: Traceback (most recent call last):
  File "/home/vscode/.local/lib/python3.14/site-packages/pandas/core/indexes/base.py", line 3816, in get_loc
    return self._engine.get_loc(casted_key)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "pandas/_libs/index.pyx", line 172, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/index.pyx", line 201, in pandas._libs.index.IndexEngine.get_loc
  File "pandas/_libs/hashtable_class_helper.pxi", line 7726, in pandas._libs.hashtable.PyObjectHas