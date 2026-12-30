"""Command-line entry point for the Retail Sales Intelligence project."""

import argparse
import json
from pathlib import Path

from src.retail_sales import run_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retail sales EDA and forecasting backtest.")
    parser.add_argument("--data", default="data/train.csv", help="Path to Kaggle train.csv")
    parser.add_argument("--output", default="outputs", help="Directory for reports and charts")
    args = parser.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(
            f"Dataset not found: {args.data}\n"
            "Download train.csv from the Kaggle Store Sales competition and place it in data/."
        )
    result = run_analysis(args.data, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
