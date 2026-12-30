"""Run the Retail Sales Intelligence analysis from the project folder.

Expected input:
    data/raw/train.csv

Optional competition files can be added later for richer analysis.
"""
from pathlib import Path

from src.retail_analysis import run_analysis
from src.forecasting import run_forecast_experiment

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "train.csv"
FIGURE_DIR = ROOT / "visualizations"
REPORT_DIR = ROOT / "reports"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Download train.csv from the Kaggle "
            "Store Sales - Time Series Forecasting competition and place it "
            "inside data/raw/."
        )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/2] Running exploratory analysis...")
    run_analysis(DATA_PATH, FIGURE_DIR, REPORT_DIR)

    print("\n[2/2] Running forecasting experiment...")
    run_forecast_experiment(DATA_PATH, REPORT_DIR)

    print("\nFinished. Check the reports/ and visualizations/ folders.")


if __name__ == "__main__":
    main()
