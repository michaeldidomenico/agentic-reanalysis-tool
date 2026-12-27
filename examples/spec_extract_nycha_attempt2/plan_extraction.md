# Analysis Plan: 1808-energy-use-feedback

 
 
 
Analysis Plan
 
Project Name: Using social norms to decrease energy use in public
 
housing
 
Project Code: 1808
 
Date Finalized: 9/24/2018
 
 
This document serves as a basis for distinguishing between planned (confirmatory) analysis and any
 
unplanned (exploratory) analysis that might be conducted on project data. This is crucial to ensuring that
 
results of statistical tests will be properly interpreted and reported. In order that the Analysis Plan fulfill this
 
purpose, it is essential that it be finalized and date-stamped before we begin looking at the data — ideally,
 
before we take possession of the data. Once this plan is finalized, a date is entered above, and the document
 
is posted publicly on our team website.
 
 
Data and Data Structure
 
This section describes variables that will be analyzed, as well as changes that will be made to the
 
raw data with respect to data structure and variables.
 
Outcome Variables to Be Analyzed:
 
New York City Housing Authority (NYCHA) residents will be mailed four energy-feedback letters.
 
The first set of letters were mailed on Friday, August 17th or Monday, August 20th and expected
 
to arrive in residents’ mailboxes on Tuesday, August 21st (based on the arrival of a letter sent to a
 
known resident living in the same neighborhood).   The two primary outcomes are energy use
 
during two outcome periods:
 
●
One week: the average daily energy use for one week after expected receipt of the first
 
letter (August 22 - 28, 2018); and
 
●
Eight week: the average daily energy use for eight weeks after expected receipt of the first
 
letter (August 22 - October 16, 2018), which includes the letter mailing period and
 
approximately two weeks after the last mailing.
 
 
Because mail would not arrive until the morning or afternoon on Tuesday, August 21st and the
 
letters would have no chance at affecting energy use behavior until after residents’ open the mail,
 
the outcome period starts on Wednesday, August 22.  In addition, some residents may not open
 
their mail every day.  To capture the same days of the week and eliminate any risk that the
 
baseline period includes a treatment day, the baseline period will cover Wednesday, August 1 -
 
Tuesday, August 14th.
 
 
 
Secondary outcomes are energy use during shorter time periods (e.g., day, morning/afternoon, by
 
week) and past the eight week outcome  period used in the primary analysis.
 
https://oes.gsa.gov
 

 
2 of 6
 
 
Raw data come from Wireless Energy Modules (WEMs) that record energy use over time similar
 
to an odometer, meaning the number on the readout is increasing over time. The data include
 
observations of unit-level energy readings at 15-minute intervals for a sample of public housing
 
units in New York City.  The analysis will use the 15-minute interval data to calculate energy use
 
(i.e., by subtracting earlier readings from later readings).  If for an unforeseen reason the
 
15-minute interval data are unavailable, the analysis will use WEM data that records unit-level
 
energy use by day.
 
 
Transformations of Variables:
 
Energy use during baseline and outcome observation periods
​
 - Outcome variables of interest will
 
be calculated from the raw 15-minute interval WEM readings. The WEMs record cumulative
 
kilowatt-hour (kWh) readings at 15-minute intervals. Energy use (
​
Y
​
) over a given time period (
​
T
​
 =
 
t
​
1
​
 – 
​
t
​
0
​
) is calculated as:
 
 
.
k
W
h
 
k
W
h
Y
 
=
 
t
1
−
 
t
0
 
 
 
The endpoints for calculating cumulative energy use over our outcome periods of interest are:
 
 
t
​
0 = 00:00 hrs on the first day of the observation period
 
t
​
1 = 00:00 hrs on the day following the last day of the observation period
 
 
Table 1: Observation Periods
 
Observation Period
 
Start (HH:MM day)
 
Stop (HH:MM day)
 
Baseline (August 1 - August 14)
 
00:00 August 1
 
00:00 August 15
 
One week (August 22 - August 28)
 
00:00 August 22
 
00:00 August 29
 
Eight week (August 22 - October 16)
 
00:00 August 22
 
00:00 October 17
 
 
Some units may not have WEMs readings for every 15-minute interval, including for the
 
observation period endpoints. In these cases endpoint WEMs readings for these units will be
 
chosen as following: 
 = the first valid WEMs reading following 00:00 hrs on the first day of the
t
★
0
 
observation period; for 
, the latest valid WEMs reading prior to 00:00 hrs on day following the
t
★
1
 
last day of the observation period. For these units define:
 
t
 
t
T
★
=
 
★
1
−
 
★
0
 
.
k
W
h
 
k
W
h
Y
★
 
=
 
t
1
★
−
 
t
0
★
 
Total energy use during the observation period for units with missing endpoints is calculated as:
 
.
Y
 
×
 
(
T
/
T
)
Y
★
 
=
 
T
★
★
 
 
The calculation assumes the average energy use over the observed period is the same as over the
 
missing periods. The threshold for making the extrapolation  is discussed in the Section: Treatment
 
of Missing Data.
 
 
https://oes.gsa.gov
 
 
3 of 6
 
 
Bedrooms for blocking
​
 - The data field for the number of bedrooms for each unit takes the
 
following values: ‘EF’ (efficiency), ‘02’ (studio), ‘03’ (1 bedroom), ‘04’ (2 bedroom), ‘05’ (3 bedroom),
 
‘06’ (4 bedroom), and ‘07’ (5 bedroom). Bedroom blocks are created by grouping units into the
 
following bedroom groups:
 
 
Table 2: Bedroom Blocks
 
Block (bedroom group)
 
Bedrooms
 
1
 
efficiency; studio; 1 bedroom
 
2
 
2 bedroom
 
3
 
3 bedroom
 
4
 
4 bedroom; 5 bedroom
 
 
Imported Variables:
 
In addition to raw energy use data, imported data will include blocking variables (i.e., development,
 
bedroom groups -- efficiency/studio or one bedroom, two bedrooms, three bedrooms, and four or
 
five bedrooms ), a dichotomous indicator for assignment to the treatment or control group,
 
baseline energy use, and an indicator for imputed baseline energy use.
 
 
Transformations of Data Structure:
 
For the  primary analysis, energy use data will be aggregated to the unit level for the outcome
 
periods of