# Synthesis Report

## Overview

- **Project:** demo_project_option_b
- **Runs executed:** 5 (3 accepted, 2 rejected)
- **Acceptance rate:** 60.0%
- **LLM cost:** $0.0134

## Estimates by Estimand

### week1_kwh
- Count: 3
- Mean: -0.1562
- Std: 0.0048
- Median: -0.1531

### week8_kwh
- Count: 3
- Mean: -0.0080
- Std: 0.0039
- Median: -0.0063

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 13 | {'Used one-week outcome period (August 22 - August 28)': 1, 'Included baseline energy use as covariate': 2, 'Included block fixed effects (development x bedroom size group)': 2, 'Used HC2 robust standard errors': 4, 'Excluded units with missing data for week1': 1, 'Used eight-week outcome period (August 22 - October 16)': 1, 'Excluded units with missing data for week8': 1, 'Model includes treatment indicator and baseline energy use as covariate': 2, 'Sample size: 2981 units': 1, 'Sample size: 3029 units': 1, 'Used OLS regression with HC2 robust standard errors.': 2, 'Model includes treatment indicator, baseline kWh, missing baseline indicator, and block fixed effects.': 2, 'Sample size represents units with complete data for outcome, treatment, and baseline.': 2} |

## Rejection Reasons

- Code execution produced invalid JSON: Error in one-week analysis: 'treatment'
Error in eight-week analysis: 'treatment'
[]
- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh