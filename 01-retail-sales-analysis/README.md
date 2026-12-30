# Retail Sales Intelligence

**Status: In progress**

## Objective
Explore historical retail sales data to understand sales patterns, differences across product families and stores, and the factors that may influence demand. The goal is to turn the analysis into useful business recommendations.

## Dataset
The current working dataset contains approximately:
- 3,000,888 training records
- 54 stores
- 33 product families
- Dates from 2013-01-01 to 2017-08-15

The dataset is based on the Kaggle Store Sales - Time Series Forecasting competition. Refer to the original competition page for the data and licensing/usage details:

https://www.kaggle.com/competitions/store-sales-time-series-forecasting

Raw data is intentionally not committed to this repository. Download it from the source and place the required files in a local `data/raw/` directory.

## Planned analysis
1. Validate schema, data types, missing values and duplicate records.
2. Study sales trends over time.
3. Compare sales across stores and product families.
4. Examine calendar patterns such as day of week, month and holidays where relevant data is available.
5. Investigate unusual values using business context rather than removing observations blindly.
6. Develop meaningful visualizations and summarize actionable findings.
7. Explore a time-aware forecasting baseline and evaluate it using an appropriate validation strategy.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.

## Project structure
- `notebooks/` — analysis notebooks
- `visualizations/` — selected charts and figures
- `data/raw/` — local source data (not tracked by Git)

## Current status
Project documentation and scope are established. Analytical results, charts and model performance will be added only after they have been produced and validated.
