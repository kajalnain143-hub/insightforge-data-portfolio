"""Exploratory analysis for the Store Sales time-series dataset."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_sales_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "store_nbr", "family", "sales"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def save_data_quality_summary(df: pd.DataFrame, output_path: Path) -> None:
    summary = pd.DataFrame({
        "metric": [
            "rows", "columns", "duplicate_rows", "missing_cells",
            "negative_sales_rows", "date_start", "date_end",
            "number_of_stores", "number_of_families"
        ],
        "value": [
            len(df), len(df.columns), int(df.duplicated().sum()),
            int(df.isna().sum().sum()), int((df["sales"] < 0).sum()),
            df["date"].min().date(), df["date"].max().date(),
            df["store_nbr"].nunique(), df["family"].nunique()
        ]
    })
    summary.to_csv(output_path, index=False)


def run_analysis(data_path: Path, figure_dir: Path, report_dir: Path) -> None:
    df = load_sales_data(data_path)
    sns.set_theme(style="whitegrid")

    save_data_quality_summary(df, report_dir / "data_quality_summary.csv")

    daily_sales = df.groupby("date", as_index=False)["sales"].sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_sales["date"], daily_sales["sales"], linewidth=1)
    ax.set(title="Total daily sales across all stores", xlabel="Date", ylabel="Sales")
    fig.tight_layout()
    fig.savefig(figure_dir / "daily_sales_trend.png", dpi=160)
    plt.close(fig)

    family_sales = (
        df.groupby("family")["sales"].sum()
        .sort_values(ascending=False).head(12).sort_values()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    family_sales.plot(kind="barh", ax=ax)
    ax.set(title="Top 12 product families by total sales", xlabel="Total sales", ylabel="")
    fig.tight_layout()
    fig.savefig(figure_dir / "top_product_families.png", dpi=160)
    plt.close(fig)

    store_sales = (
        df.groupby("store_nbr")["sales"].sum()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    store_sales.plot(kind="bar", ax=ax)
    ax.set(title="Total sales by store", xlabel="Store number", ylabel="Total sales")
    fig.tight_layout()
    fig.savefig(figure_dir / "sales_by_store.png", dpi=160)
    plt.close(fig)

    weekday_sales = df.assign(
        day_name=df["date"].dt.day_name()
    ).groupby("day_name")["sales"].mean()
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]
    weekday_sales = weekday_sales.reindex(weekday_order)
    fig, ax = plt.subplots(figsize=(10, 5))
    weekday_sales.plot(kind="bar", ax=ax)
    ax.set(title="Average sales by day of week", xlabel="", ylabel="Average sales")
    fig.tight_layout()
    fig.savefig(figure_dir / "average_sales_by_weekday.png", dpi=160)
    plt.close(fig)

    # Save concise, data-derived tables so findings can be checked rather than guessed.
    family_table = (
        df.groupby("family", as_index=False)["sales"].agg(["sum", "mean", "median"])
        .sort_values("sum", ascending=False)
    )
    family_table.to_csv(report_dir / "product_family_summary.csv")

    store_table = (
        df.groupby("store_nbr", as_index=False)["sales"].agg(["sum", "mean", "median"])
        .sort_values("sum", ascending=False)
    )
    store_table.to_csv(report_dir / "store_summary.csv")

    print(f"Loaded {len(df):,} rows from {df['date'].min().date()} to {df['date'].max().date()}")
    print("Saved data-quality tables and four exploratory charts.")
