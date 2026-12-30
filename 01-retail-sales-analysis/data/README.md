# Dataset setup

Download the competition data from the official Kaggle page:

https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data

Place at least `train.csv` in this directory:

```text
data/
└── train.csv
```

The analysis script expects these columns:

- `date`
- `store_nbr`
- `family`
- `sales`
- `onpromotion`

The raw data is intentionally excluded from Git. Follow Kaggle's terms and competition rules when downloading and using it. Never commit credentials or Kaggle API tokens.
