import pandas as pd

from src.retail_sales import add_calendar_features, add_lag_features, quality_report


def sample_data():
    dates = pd.date_range("2024-01-01", periods=35, freq="D")
    return pd.DataFrame({
        "date": list(dates) * 2,
        "store_nbr": [1] * 35 + [2] * 35,
        "family": ["GROCERY"] * 70,
        "sales": list(range(35)) + list(range(100, 135)),
        "onpromotion": [0] * 70,
    })


def test_calendar_features():
    result = add_calendar_features(sample_data())
    assert {"day_of_week", "month", "is_weekend"}.issubset(result.columns)
    assert result.loc[0, "day_of_week"] == 0


def test_lags_do_not_cross_store_series():
    result = add_lag_features(sample_data())
    first_store = result[result["store_nbr"] == 1].sort_values("date")
    second_store = result[result["store_nbr"] == 2].sort_values("date")
    assert pd.isna(first_store.iloc[0]["sales_lag_1"])
    assert second_store.iloc[1]["sales_lag_1"] == 100


def test_quality_report_counts_rows():
    report = quality_report(sample_data())
    assert report["rows"] == 70
    assert report["stores"] == 2


def test_rolling_features_use_only_prior_rows_within_each_series():
    result = add_lag_features(sample_data())
    first_store = result[result["store_nbr"] == 1].sort_values("date")
    second_store = result[result["store_nbr"] == 2].sort_values("date")

    # On day 8, the seven-day mean must use days 1-7, never the current day.
    assert first_store.iloc[7]["sales_roll_mean_7"] == 3
    assert second_store.iloc[7]["sales_roll_mean_7"] == 103

    # The 28-day feature first becomes available on day 29.
    assert pd.isna(first_store.iloc[27]["sales_roll_mean_28"])
    assert first_store.iloc[28]["sales_roll_mean_28"] == 13.5
