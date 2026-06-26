# Store Sales — Time-Series Forecasting

Exploratory data analysis **and** a gradient-boosted forecasting model for the Kaggle
[**Store Sales – Time Series Forecasting**](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
competition, based on the Corporación Favorita grocery dataset (Ecuador, 2013–2017).
The model predicts daily unit sales for every store × product-family pair over a 16-day horizon.

**Validation RMSLE: 0.41** (last 16 days of training, the competition metric).

## What's here

- **`explore_sales.py`** — loads the data, checks for missing values, merges store
  metadata and oil prices into the sales table, and produces the EDA visualizations below.
- **`store_sales_forecast.py`** — end-to-end forecasting pipeline: feature engineering,
  time-based validation, model training, and `submission.csv` generation.
- **`store_sales_forecast.ipynb`** — exploratory notebook.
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

## The forecasting model

A single [`HistGradientBoostingRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)
trained on `log1p(sales)` (so errors are penalized in the same log space as the RMSLE metric).

**Features**
- **Calendar:** year, month, day, day-of-week, day-of-year, week-of-year, weekend / month-start /
  month-end flags, and an Ecuadorian **payday** flag (15th + month-end).
- **Categorical** (handled natively by the model): store, product family, city, state, store type, cluster.
- **External signals:** `onpromotion`, daily WTI oil price (gap-filled), and a national-holiday flag.
- **Lag / rolling:** sales lagged by the 16-day horizon, plus 7/14/30-day rolling means and a 14-day
  rolling std of that lagged series — shifted so every test row is built only from **known** past
  sales (no leakage).

**Validation:** the last 16 days of training are held out (matching the real 16-day test horizon)
and scored with RMSLE. Predicted vs. actual total daily sales:

![Validation — actual vs predicted](Output/forecast_validation.png)

The model then refits on all training data and writes `submission.csv`.

## Tech

Python · pandas · numpy · scikit-learn · matplotlib · seaborn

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
pip install pandas numpy scikit-learn matplotlib seaborn
python explore_sales.py            # EDA charts
python store_sales_forecast.py     # train model -> validation RMSLE + submission.csv
```

## Possible next steps

- Per-family or per-store-type models (sales scale varies widely across families)
- Richer holiday handling (local/regional events, paydays, earthquake-relief period)
- A LightGBM/XGBoost comparison and light hyperparameter tuning
- Recursive multi-step lags to exploit information closer to each forecast day
