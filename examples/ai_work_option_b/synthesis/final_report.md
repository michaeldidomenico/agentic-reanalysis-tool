# Synthesis Report

## Overview

- **Project:** demo_project_option_b
- **Runs executed:** 3 (2 accepted, 1 rejected)
- **Acceptance rate:** 66.7%
- **LLM cost:** $0.0131

## Estimates by Estimand

### week1_kwh
- Count: 2
- Mean: -0.1630
- Std: 0.0000
- Median: -0.1630

### week8_kwh
- Count: 2
- Mean: -0.0134
- Std: 0.0000
- Median: -0.0134

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 8 | {'Model includes treatment indicator, baseline energy use, and block fixed effects': 2, 'Robust standard errors (HC2) used for inference': 2, 'Missing outcome data excluded from analysis': 2, 'Baseline energy use included as covariate to enhance precision': 2, 'Sample size: 2981 units': 1, 'Model includes: treatment indicator, baseline kWh, block fixed effects': 2, 'Missing data handled by listwise deletion': 2, 'Sample size: 3029 units': 1} |

## Rejection Reasons

- Invalid outcome column(s) after retry: avg_daily_week1, avg_daily_week8. Valid columns: apartment_id, baseline_kwh, bedrooms, development, occupants, prior_year_kwh, sqft, treatment, valid_week1, valid_week8, week1_kwh, week8_kwh