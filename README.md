# Store Sales — Time-Series EDA & Forecasting

Exploratory data analysis (and a forecasting work-in-progress) for the Kaggle
[**Store Sales – Time Series Forecasting**](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
competition, based on the Corporación Favorita grocery dataset (Ecuador, 2013–2017).

## What's here

- **`explore_sales.py`** — loads the data, checks for missing values, merges store
  metadata and oil prices into the sales table, and produces the visualizations below.
- **`store_sales_forecast.ipynb`** — notebook scaffold for the forecasting model (in progress).
- **`Output/`** — generated charts.

## Exploratory findings

**Total daily sales across all stores (2013–2017)** — clear upward trend with strong
seasonal spikes (notably end-of-year):

![Total daily sales over time](Output/Figure_1.png)

**Sales distribution by store type** — store "type" is a meaningful driver of sales volume:

![Distribution of sales by store type](Output/Distribution%20of%20sales%20by%20store%20type.png)

**WTI oil price over time** — Ecuador's economy is oil-dependent, so oil price is a
candidate external regressor for the forecast:

![Daily WTI oil prices](Output/oil_prices.png)

## Tech

Python · pandas · matplotlib · seaborn

## Getting the data

The dataset is **not** included in this repo (the competition's `train.csv` alone is ~120 MB
and Kaggle's terms cover redistribution). Download it yourself:

1. Join the competition on Kaggle (link above) and accept its rules.
2. Download the CSVs into a `kaggle_data/` folder next to the scripts, **or** let the
   notebook pull it via [`kagglehub`](https://github.com/Kaggle/kagglehub).

Expected files: `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`,
`transactions.csv`, `sample_submission.csv`.

## Run

```bash
pip install pandas matplotlib seaborn
python explore_sales.py
```

## Status

Done: data loading, cleaning checks, and exploratory visualizations.
Next: feature engineering (calendar/lag/rolling features) and a gradient-boosted forecaster.
