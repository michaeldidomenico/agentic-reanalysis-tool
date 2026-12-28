# Synthesis Report

## Overview

- **Project:** run30
- **Runs executed:** 30 (29 accepted, 1 rejected)
- **Acceptance rate:** 96.7%
- **LLM cost:** $0.5727 ($0.0197/run), 1,869,457 tokens

## Primary Outcome Distributions

### avg_daily_kwh|1 week
- **28 runs** | mean -4.2466 | median -4.2407 | std 0.0260 | range [-4.3384, -4.2254]
- Duplicate results dropped: 8

![avg_daily_kwh|1 week distribution](hist_avg_daily_kwh_1_week.svg)

```
  -4.3384 |#####                                   | 2
  -4.3290 |                                        | 0
  -4.3196 |                                        | 0
  -4.3102 |                                        | 0
  -4.3008 |                                        | 0
  -4.2913 |                                        | 0
  -4.2819 |                                        | 0
  -4.2725 |                                        | 0
  -4.2631 |                                        | 0
  -4.2537 |##########                              | 4
  -4.2443 |########################################| 16
  -4.2348 |###############                         | 6
```

- **Outlier runs** (>2σ from the mean):
  - `run_0026` -4.3384 (-3.5σ)
  - `run_0018` -4.3384 (-3.5σ)

### avg_daily_kwh|8 week
- **27 runs** | mean -4.1165 | median -4.1103 | std 0.0344 | range [-4.2904, -4.0992]
- Duplicate results dropped: 1

![avg_daily_kwh|8 week distribution](hist_avg_daily_kwh_8_week.svg)

```
  -4.2904 |##                                      | 1
  -4.2744 |                                        | 0
  -4.2585 |                                        | 0
  -4.2426 |                                        | 0
  -4.2266 |                                        | 0
  -4.2107 |                                        | 0
  -4.1948 |                                        | 0
  -4.1788 |                                        | 0
  -4.1629 |                                        | 0
  -4.1470 |                                        | 0
  -4.1310 |#####                                   | 3
  -4.1151 |########################################| 23
```

- **Outlier runs** (>2σ from the mean):
  - `run_0026` -4.2904 (-5.1σ)

## All Canonical Outcomes

| Outcome | Runs | Mean | Std | Median | Class |
|---|---:|---:|---:|---:|---|
| avg_daily_kwh|1 week | 28 | -4.2466 | 0.0260 | -4.2407 | plan |
| avg_daily_kwh|8 week | 27 | -4.1165 | 0.0344 | -4.1103 | plan |
| avg_daily_kwh|week 2 | 13 | -4.0756 | 0.0051 | -4.0734 | exploratory |
| avg_daily_kwh|week 8 | 13 | -4.0867 | 0.0590 | -4.0686 | exploratory |
| avg_daily_kwh|week 3 | 11 | -4.1614 | 0.0043 | -4.1613 | exploratory |
| avg_daily_kwh|week 4 | 11 | -4.1069 | 0.0059 | -4.1044 | exploratory |
| avg_daily_kwh|week 5 | 11 | -4.0937 | 0.0062 | -4.0950 | exploratory |
| avg_daily_kwh|week 6 | 11 | -4.0448 | 0.0036 | -4.0456 | exploratory |
| avg_daily_kwh|week 7 | 11 | -4.0908 | 0.0041 | -4.0923 | exploratory |
| avg_daily_kwh|day 1 | 5 | -4.1503 | 0.0048 | -4.1541 | exploratory |
| avg_daily_kwh|weeks 2 to 8 | 4 | -4.0902 | 0.0023 | -4.0916 | exploratory |
| avg_daily_kwh|weeks 5 to 8 | 2 | -4.0795 | 0.0017 | -4.0795 | exploratory |
| avg_daily_kwh|weeks 1 to 4 | 1 | -4.1475 | 0.0000 | -4.1475 | exploratory |
| total_kwh|1 week | 1 | -4.2441 | 0.0000 | -4.2441 | plan |
| total_kwh|8 week | 1 | -4.1121 | 0.0000 | -4.1121 | plan |
| total_kwh|week 4 | 1 | -4.1070 | 0.0000 | -4.1070 | exploratory |

## Decision Audit

Decision themes mentioned across **29 runs** (keyword search over the analysts' own notes; most common first):

| Decision theme | Runs | Share |
|---|---:|---:|
| Block / fixed effects | 29 | 100% |
| Baseline covariate adjustment | 28 | 97% |
| Coverage threshold (>= 75%) | 26 | 90% |
| Sensor / malfunction exclusion | 25 | 86% |
| Endpoint extrapolation (T/T*) | 25 | 86% |
| HC2 robust standard errors | 24 | 83% |
| Imputation of missing values | 15 | 52% |
| Multiple-comparison adjustment | 11 | 38% |
| ITT framing | 8 | 28% |
| Non-robust / classical SEs | 3 | 10% |
| Sensitivity / robustness checks | 2 | 7% |
| Outlier trim / winsorize | 1 | 3% |
| Clustered standard errors | 1 | 3% |

- **Nearly all runs** (≥ 75%): Block / fixed effects, Baseline covariate adjustment, Coverage threshold (>= 75%), Sensor / malfunction exclusion, Endpoint extrapolation (T/T*), HC2 robust standard errors.
- **Rare choices** (≤ 25%): Non-robust / classical SEs, Sensitivity / robustness checks, Outlier trim / winsorize, Clustered standard errors.

### Decisions behind outlier estimates

**`run_0026` — avg_daily_kwh|1 week = -4.3384 (-3.5σ)**
  - Outcome derived from 15-min cumulative readings as mean valid increment x 96 (plan's Y = Y* x T/T* extrapolation). Sensor-invalid readings (is_valid==0) treated as missing and excluded from the mean; 0 unit(s) dropped by the >=75% complete…

**`run_0018` — avg_daily_kwh|1 week = -4.3384 (-3.5σ)**
  - Confirmatory primary analysis. Outcome = average daily energy use (kWh/day) from cumulative WEM readings; only is_valid==1 readings used. Baseline covariate (avg daily kWh during Aug 1-14) included. The imputed-baseline indicator was const…

**`run_0026` — avg_daily_kwh|8 week = -4.2904 (-5.1σ)**
  - Outcome derived from 15-min cumulative readings as mean valid increment x 96 (plan's Y = Y* x T/T* extrapolation). Sensor-invalid readings (is_valid==0) treated as missing and excluded from the mean; 0 unit(s) dropped by the >=75% complete…

**`run_0016` — avg_daily_kwh|week 4 = -4.1188 (-2.0σ)**
  - Primary research question 1. Outcome = (cum(t1*)-cum(t0*))*(7d/T*)/7 from cumulative_kwh (is_valid==0 readings excluded). Analytic sample = units with T*/T >= 0.75. Covariates: baseline_avg (implied baseline_energy_use) and baseline_missin…
  - Primary research question 2. Identical specification to the one-week model. Because the last observed reading is Oct 16 23:45, the endpoint t1* is that reading and the period total is rescaled by T/T* (56d / 55d23h45m). Analytic sample = u…

**`run_0001` — avg_daily_kwh|week 4 = -4.1188 (-2.0σ)**
  - ITT effect of assignment to the energy-feedback letter group on average daily energy use (kWh/day). OLS with HC2 heteroskedasticity-robust SE; covariate baseline_energy_use = mean daily energy over Aug 1-14, 2018 (day-level, missing days i…

**`run_0018` — avg_daily_kwh|week 8 = -4.2904 (-3.5σ)**
  - Confirmatory primary analysis. Outcome = average daily energy use (kWh/day) from cumulative WEM readings; only is_valid==1 readings used. Baseline covariate (avg daily kWh during Aug 1-14) included. The imputed-baseline indicator was const…

*No decision text was repeated verbatim — each run documented its
own choices. See the theme frequencies above for common vs. rare choices.*

## Rejection Reasons

- Results validation: Result[0] failed schema validation: 1 validation error for ResultRecord
confidence_interval
  Input should be a valid list [type=list_type, input_value={'level': 0.95, 'lower': ...079, 'upper': -4.043252}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/list_typ
