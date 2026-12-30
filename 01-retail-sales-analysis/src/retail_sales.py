"""Reproducible analysis utilities for the Retail Sales Intelligence project."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


REQUIRED_COLUMNS = {"date", "store_nbr", "family", "sales", "onpromotion"}
KEY_COLUMNS = ["store_nbr", "family"]


def load_sales(path: str | Path) -> pd.DataFrame:
    """Load and validate the minimum schema without silently changing records."""
    frame = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame.copy()
    frame["sales"] = pd.to_numeric(frame["sales"], errors="coerce")
    frame["onpromotion"] = pd.to_numeric(frame["onpromotion"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("The date column contains unparseable values.")
    return frame.sort_values(KEY_COLUMNS + ["date"]).reset_index(drop=True)


def quality_report(frame: pd.DataFrame) -> dict:
    """Return transparent quality checks; negative sales are reported, not deleted."""
    return {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "date_min": str(frame["date"].min().date()),
        "date_max": str(frame["date"].max().date()),
        "stores": int(frame["store_nbr"].nunique()),
        "product_families": int(frame["family"].nunique()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_by_column": {k: int(v) for k, v in frame.isna().sum().items()},
        "negative_sales_rows": int((frame["sales"] < 0).sum()),
        "zero_sales_rows": int((frame["sales"] == 0).sum()),
    }


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["day_of_week"] = result["date"].dt.dayofweek
    result["day_of_month"] = result["date"].dt.day
    result["month"] = result["date"].dt.month
    result["year"] = result["date"].dt.year
    result["week_of_year"] = result["date"].dt.isocalendar().week.astype(int)
    result["is_weekend"] = result["day_of_week"].isin([5, 6]).astype("int8")
    return result


def add_lag_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create historical features within each store-family series."""
    result = frame.sort_values(KEY_COLUMNS + ["date"]).copy()
    grouped = result.groupby(KEY_COLUMNS, sort=False)["sales"]
    for lag in (1, 7, 14, 28):
        result[f"sales_lag_{lag}"] = grouped.shift(lag)
    # transform preserves the original row index and keeps each store-family
    # history isolated, avoiding fragile MultiIndex alignment from rolling().
    result["sales_roll_mean_7"] = result.groupby(
        KEY_COLUMNS, sort=False
    )["sales"].transform(lambda values: values.shift(1).rolling(7, min_periods=7).mean())
    result["sales_roll_mean_28"] = result.groupby(
        KEY_COLUMNS, sort=False
    )["sales"].transform(lambda values: values.shift(1).rolling(28, min_periods=28).mean())
    return result


def save_eda_charts(frame: pd.DataFrame, output_dir: str | Path) -> list[str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    created = []

    daily = frame.groupby("date", as_index=False)["sales"].sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily["date"], daily["sales"], linewidth=1)
    ax.set(title="Total daily sales", xlabel="Date", ylabel="Sales")
    fig.tight_layout()
    path = output / "daily_sales_trend.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)

    family = (frame.groupby("family")["sales"].sum()
              .sort_values(ascending=False).head(12).sort_values())
    fig, ax = plt.subplots(figsize=(10, 6))
    family.plot(kind="barh", ax=ax)
    ax.set(title="Top 12 product families by total sales", xlabel="Sales", ylabel="")
    fig.tight_layout()
    path = output / "sales_by_family.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)

    store = (frame.groupby("store_nbr")["sales"].sum()
             .sort_values(ascending=False).head(15).sort_values())
    fig, ax = plt.subplots(figsize=(10, 6))
    store.plot(kind="barh", ax=ax)
    ax.set(title="Top 15 stores by total sales", xlabel="Sales", ylabel="Store")
    fig.tight_layout()
    path = output / "sales_by_store.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)

    monthly = frame.assign(month=frame["date"].dt.month).groupby("month")["sales"].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    monthly.plot(kind="bar", ax=ax)
    ax.set(title="Average sales by calendar month", xlabel="Month", ylabel="Mean sales per row")
    fig.tight_layout()
    path = output / "monthly_sales_pattern.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)
    return created


def run_one_step_backtest(frame: pd.DataFrame, output_dir: str | Path,
                          sample_size: int = 180_000, random_state: int = 42) -> dict:
    """Evaluate a one-day-ahead rolling forecast on the final 28 calendar days.

    Lag features for a validation date use sales observed before that date. This is
    a rolling one-step evaluation, not a fixed-origin 28-day forecast.
    """
    engineered = add_calendar_features(add_lag_features(frame))
    feature_cols = [
        "store_nbr", "day_of_week", "day_of_month", "month", "year",
        "week_of_year", "is_weekend", "onpromotion", "sales_lag_1",
        "sales_lag_7", "sales_lag_14", "sales_lag_28",
        "sales_roll_mean_7", "sales_roll_mean_28",
    ]
    engineered = engineered.dropna(subset=feature_cols + ["sales"]).copy()
    cutoff = frame["date"].max() - pd.Timedelta(days=27)
    train = engineered[engineered["date"] < cutoff]
    valid = engineered[engineered["date"] >= cutoff]
    if train.empty or valid.empty:
        raise ValueError("Not enough dated history to create the 28-day validation split.")

    # One-hot encode family to avoid imposing a fake numeric ordering on categories.
    train_x = pd.get_dummies(train[feature_cols + ["family"]], columns=["family"], dtype=np.uint8)
    valid_x = pd.get_dummies(valid[feature_cols + ["family"]], columns=["family"], dtype=np.uint8)
    valid_x = valid_x.reindex(columns=train_x.columns, fill_value=0)

    if len(train_x) > sample_size:
        train_x = train_x.sample(sample_size, random_state=random_state)
        train_y = train.loc[train_x.index, "sales"]
    else:
        train_y = train.loc[train_x.index, "sales"]
    valid_y = valid.loc[valid_x.index, "sales"]

    model = HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=random_state
    )
    model.fit(train_x, np.log1p(train_y.clip(lower=0)))
    prediction = np.maximum(np.expm1(model.predict(valid_x)), 0)

    # Seasonal naive baseline: use the same store-family series' previous-week sales.
    baseline = valid["sales_lag_7"].clip(lower=0).to_numpy()
    result = {
        "validation_type": "rolling one-step-ahead; actual prior-day observations are available",
        "validation_start": str(valid["date"].min().date()),
        "validation_end": str(valid["date"].max().date()),
        "training_rows_used": int(len(train_x)),
        "validation_rows": int(len(valid_y)),
        "baseline_lag_7_mae": float(mean_absolute_error(valid_y, baseline)),
        "model_mae": float(mean_absolute_error(valid_y, prediction)),
        "baseline_lag_7_rmse": float(np.sqrt(mean_squared_error(valid_y, baseline))),
        "model_rmse": float(np.sqrt(mean_squared_error(valid_y, prediction))),
        "note": "Metrics are one-step rolling validation results, not a multi-week fixed-origin forecast.",
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    comparison = pd.DataFrame({"actual": valid_y.to_numpy(), "baseline": baseline, "model": prediction})
    comparison.head(500).to_csv(output / "validation_sample.csv", index=False)
    return result


def run_analysis(data_path: str | Path, output_dir: str | Path) -> dict:
    frame = load_sales(data_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = quality_report(frame)
    (output / "data_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    charts = save_eda_charts(frame, output / "figures")
    metrics = run_one_step_backtest(frame, output)
    return {"quality": report, "charts": charts, "model": metrics}
