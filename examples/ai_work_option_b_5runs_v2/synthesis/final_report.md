# Synthesis Report

## Overview

- **Project:** demo_project_option_b
- **Runs executed:** 5 (4 accepted, 1 rejected)
- **Acceptance rate:** 80.0%
- **LLM cost:** $0.0090

## Estimates by Estimand

### avg_daily_week1
- Count: 1
- Mean: 0.0066
- Std: 0.0000
- Median: 0.0066

### avg_daily_week8
- Count: 1
- Mean: 0.0017
- Std: 0.0000
- Median: 0.0017

### week1_kwh
- Count: 3
- Mean: -0.0201
- Std: 0.0936
- Median: 0.0460

### week8_kwh
- Count: 3
- Mean: 0.0605
- Std: 0.0473
- Median: 0.0939

## Decision Audit

| Decision Point | Unique Choices | Choice Counts |
|----------------|----------------|---------------|
| Agent choice | 14 | {'Used HC2 robust standard errors': 2, 'Block fixed effects included (development x bedroom group)': 2, 'Baseline energy use included as covariate': 2, 'Model estimated using OLS with cluster-robust standard errors': 2, 'Using complete-case analysis for primary estimands': 2, 'Heteroskedasticity-robust standard errors (HC2) used': 2, 'Model includes baseline energy use and block fixed effects': 2, 'Model includes treatment indicator and baseline energy use as covariates': 2, 'Block fixed effects included for development and bedroom size combinations': 2, 'Using week1_kwh as outcome variable': 1, 'Sample size: 2981': 1, 'Model includes treatment indicator, baseline kWh, missing baseline indicator, and block fixed effects': 2, 'Using week8_kwh as outcome variable': 1, 'Sample size: 3029': 1} |

## Rejection Reasons

- Ungrounded outcome name(s) after retry: week1_kwh, week8_kwh. Outcome names must appear in the analysis code or DECISIONS.md.