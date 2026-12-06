# Analysis Plan

## Primary Outcome
The two primary outcomes are energy use during two outcome periods:
- **One week**: the average daily energy use for one week after expected receipt of the first letter (August 22 - 28, 2018);
- **Eight week**: the average daily energy use for eight weeks after expected receipt of the first letter (August 22 - October 16, 2018).

## Planned Analyses
- **Research question 1**: Do public housing residents reduce average daily energy use in the week after they are sent the first feedback letter on their energy use?
- **Research question 2**: Do public housing residents reduce average daily energy use in the eight week period when they are sent four feedback letters on their energy use?

The primary statistical model for both research questions is:

$$Y_{ib} = \beta_0 + \beta_1 T_{ib} + Z'_{ib} \beta + b_b + \epsilon_{ib}$$

where $Y_{ib}$ is average daily energy use during the one-week or eight-week outcome period.

## Hard Constraints
- The analytic sample will exclude units with missing data for more than 75 percent of the outcome period of interest.
- Units sent non-personalized letters (or control units with missing data) will be excluded from analysis of one-week effects.
- Units sent more than two non-personalized letters (or control units with missing data for more than two periods) will be excluded from analysis of eight-week effects.

## Ambiguities
- A primary limitation to this study is uncertainty about the size of the analytic sample, since WEMs sometimes do not operate properly, which results in missing data.
- The exact “break-even” point for a meaningful effect size is difficult to estimate due to uncertainties about utility costs associated with units mailed letters.

## Study Design
This document serves as a basis for distinguishing between planned (confirmatory) analysis and any unplanned (exploratory) analysis that might be conducted on project data. The analysis will use the 15-minute interval data to calculate energy use. The data include observations of unit-level energy readings at 15-minute intervals for a sample of public housing units in New York City.