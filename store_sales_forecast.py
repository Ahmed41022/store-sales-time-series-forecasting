"""
Store Sales — Time-Series Forecasting (Kaggle / Corporación Favorita)

Trains a gradient-boosted model to forecast daily unit sales per
(store, product family). Approach:

  * merge store metadata, oil prices, and national holidays
  * engineer calendar features + lag/rolling features (shifted by the 16-day
    forecast horizon, so they're available for the test window without leakage)
  * model log1p(sales) with sklearn's HistGradientBoostingRegressor
  * validate on the last 16 days of training data using RMSLE
    (the competition metric), then refit on all data and write submission.csv

Run:  python store_sales_forecast.py
Needs: pandas, numpy, scikit-learn, matplotlib  +  the CSVs in kaggle_data/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

DATA_DIR = "kaggle_data"
OUT_DIR = "Output"
HORIZON = 16  # test spans 2017-08-16..31; lags must reach >= 16 days back

CATEGORICAL = ["store_nbr", "family", "city", "state", "type", "cluster"]


def load():
    print("Loading data...")
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), parse_dates=["date"])
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), parse_dates=["date"])
    stores = pd.read_csv(os.path.join(DATA_DIR, "stores.csv"))
    oil = pd.read_csv(os.path.join(DATA_DIR, "oil.csv"), parse_dates=["date"])
    holidays = pd.read_csv(os.path.join(DATA_DIR, "holidays_events.csv"), parse_dates=["date"])
    return train, test, stores, oil, holidays


def national_holiday_dates(holidays):
    """Dates that are genuine, observed national holidays."""
    h = holidays[(holidays["locale"] == "National") & (~holidays["transferred"])]
    h = h[h["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"])]
    return set(h["date"])


def daily_oil(oil):
    """Fill the (gappy, weekday-only) oil series to a continuous daily one."""
    full = pd.DataFrame({"date": pd.date_range(oil["date"].min(), "2017-08-31")})
    oil = full.merge(oil, on="date", how="left")
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate().bfill().ffill()
    return oil


def build_features(train, test, stores, oil, holidays):
    print("Building features...")
    hol = national_holiday_dates(holidays)
    oil = daily_oil(oil)

    # Stack train + test so lags/encodings are consistent across the boundary.
    test = test.copy()
    test["sales"] = np.nan
    df = pd.concat([train, test], ignore_index=True)
    df = df.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")

    # Calendar
    d = df["date"].dt
    df["year"] = d.year
    df["month"] = d.month
    df["day"] = d.day
    df["dayofweek"] = d.dayofweek
    df["dayofyear"] = d.dayofyear
    df["weekofyear"] = d.isocalendar().week.astype("int32")
    df["is_weekend"] = (d.dayofweek >= 5).astype("int8")
    df["is_month_start"] = d.is_month_start.astype("int8")
    df["is_month_end"] = d.is_month_end.astype("int8")
    df["payday"] = ((df["day"] == 15) | d.is_month_end).astype("int8")  # Ecuador pays mid/end month
    df["is_holiday"] = df["date"].isin(hol).astype("int8")

    # Lag / rolling features per (store, family), shifted by the forecast horizon
    # so every test row can be filled purely from known training sales.
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df["lag_16"] = df.groupby(["store_nbr", "family"])["sales"].shift(HORIZON)
    # Rolling stats of the already-shifted series, computed within each group.
    grp = df.groupby(["store_nbr", "family"])["lag_16"]
    for w in (7, 14, 30):
        df[f"roll_mean_{w}"] = grp.rolling(w, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    df["roll_std_14"] = grp.rolling(14, min_periods=2).std().reset_index(level=[0, 1], drop=True)

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")

    return df


def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))


def make_model():
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train, test, stores, oil, holidays = load()
    df = build_features(train, test, stores, oil, holidays)

    feature_cols = CATEGORICAL + [
        "onpromotion", "dcoilwtico",
        "year", "month", "day", "dayofweek", "dayofyear", "weekofyear",
        "is_weekend", "is_month_start", "is_month_end", "payday", "is_holiday",
        "lag_16", "roll_mean_7", "roll_mean_14", "roll_mean_30", "roll_std_14",
    ]

    is_train = df["sales"].notna()
    train_df = df[is_train]
    test_df = df[~is_train]

    # ---- Time-based validation: hold out the last HORIZON days of training ----
    cutoff = train_df["date"].max() - pd.Timedelta(days=HORIZON - 1)
    tr = train_df[train_df["date"] < cutoff]
    val = train_df[train_df["date"] >= cutoff]
    print(f"Validation window: {val['date'].min().date()} -> {val['date'].max().date()} "
          f"({len(val):,} rows)")

    model = make_model()
    print("Training (validation split)...")
    model.fit(tr[feature_cols], np.log1p(tr["sales"]))
    val_pred = np.expm1(model.predict(val[feature_cols]))
    score = rmsle(val["sales"].values, val_pred)
    print(f"\n*** Validation RMSLE: {score:.4f} ***\n")

    # Validation plot: total daily sales, actual vs predicted
    vp = val.assign(pred=np.clip(val_pred, 0, None))
    agg = vp.groupby("date").agg(actual=("sales", "sum"), pred=("pred", "sum"))
    plt.figure(figsize=(12, 5))
    plt.plot(agg.index, agg["actual"], label="Actual", marker="o")
    plt.plot(agg.index, agg["pred"], label="Predicted", marker="o", linestyle="--")
    plt.title(f"Validation: total daily sales — actual vs predicted (RMSLE {score:.4f})")
    plt.xlabel("Date"); plt.ylabel("Total sales"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "forecast_validation.png"), dpi=110)
    print(f"Saved {OUT_DIR}/forecast_validation.png")

    # ---- Refit on ALL training data, predict the test set ----
    print("Refitting on full training data...")
    final = make_model()
    final.fit(train_df[feature_cols], np.log1p(train_df["sales"]))
    test_pred = np.clip(np.expm1(final.predict(test_df[feature_cols])), 0, None)

    submission = pd.DataFrame({"id": test_df["id"].astype(int), "sales": test_pred})
    submission = submission.sort_values("id")
    submission.to_csv("submission.csv", index=False)
    print(f"Wrote submission.csv ({len(submission):,} rows)")


if __name__ == "__main__":
    main()
