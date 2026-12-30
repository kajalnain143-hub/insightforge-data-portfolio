"""A simple, reproducible store-family demand forecasting experiment.

The final 28 calendar days are held out. Lag features are created within each
store/product-family series. A seasonal lag-7 forecast is compared with a
small HistGradientBoostingRegressor trained on a reproducible sample.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.sort_values(["store_nbr", "family", "date"]).copy()
    group_keys = ["store_nbr", "family"]
    grouped_sales = data.groupby(group_keys, sort=False)["sales"]

    for lag in (7, 14, 28):
        data[f"sales_lag_{lag}"] = grouped_sales.shift(lag)

    data["rolling_mean_7"] = grouped_sales.transform(
        lambda values: values.shift(1).rolling(7, min_periods=7).mean()
    )
    data["rolling_mean_28"] = grouped_sales.transform(
        lambda values: values.shift(1).rolling(28, min_periods=28).mean()
    )

    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["day_of_month"] = data["date"].dt.day
    data["year"] = data["date"].dt.year
    data["store_nbr"] = data["store_nbr"].astype("category").cat.codes
    data["family"] = data["family"].astype("category").cat.codes

    return data.dropna(subset=[
        "sales_lag_7", "sales_lag_14", "sales_lag_28",
        "rolling_mean_7", "rolling_mean_28"
    ])


def rmsle(y_true, y_pred) -> float:
    y_pred = np.maximum(0, y_pred)
    return float(np.sqrt(mean_squared_error(
        np.log1p(np.maximum(0, y_true)), np.log1p(y_pred)
    )))


def run_forecast_experiment(data_path: Path, report_dir: Path) -> None:
    df = pd.read_csv(data_path, parse_dates=["date"])
    df = df[["date", "store_nbr", "family", "sales"]].copy()
    df["sales"] = df["sales"].clip(lower=0)

    cutoff = df["date"].max() - pd.Timedelta(days=28)
    featured = make_features(df)
    train = featured[featured["date"] <= cutoff].copy()
    valid = featured[featured["date"] > cutoff].copy()

    feature_cols = [
        "store_nbr", "family", "day_of_week", "month", "day_of_month",
        "year", "sales_lag_7", "sales_lag_14", "sales_lag_28",
        "rolling_mean_7", "rolling_mean_28"
    ]
    if train.empty or valid.empty:
        raise ValueError("Not enough history for the selected 28-day holdout.")

    # Sampling keeps the experiment practical on a regular laptop.
    train_sample = train.sample(
        n=min(250_000, len(train)), random_state=42
    )
    model = HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=42
    )
    model.fit(train_sample[feature_cols], np.log1p(train_sample["sales"]))

    predicted_log = model.predict(valid[feature_cols])
    predictions = np.expm1(predicted_log).clip(min=0)
    seasonal_predictions = valid["sales_lag_7"].to_numpy().clip(min=0)
    actual = valid["sales"].to_numpy()

    results = pd.DataFrame([
        {
            "model": "Seasonal naive (lag 7)",
            "MAE": mean_absolute_error(actual, seasonal_predictions),
            "RMSE": np.sqrt(mean_squared_error(actual, seasonal_predictions)),
            "RMSLE": rmsle(actual, seasonal_predictions)
        },
        {
            "model": "HistGradientBoosting (sampled training data)",
            "MAE": mean_absolute_error(actual, predictions),
            "RMSE": np.sqrt(mean_squared_error(actual, predictions)),
            "RMSLE": rmsle(actual, predictions)
        }
    ])
    results.to_csv(report_dir / "forecast_model_comparison.csv", index=False)
    print(results.to_string(index=False))
    print(f"Training rows used: {len(train_sample):,}; validation rows: {len(valid):,}")
