# Sample Data: Customer Churn

Synthetic customer churn dataset for the ClearClass demo. 800 customers with
six numerical features and a binary churn label.

## Features

| Column                     | Type  | Description                           | Possible range |
| -------------------------- | ----- | ------------------------------------- | -------------- |
| `tenure_months`            | float | Months the customer has been active   | 0.5 -- 72      |
| `monthly_spend`            | float | Average monthly spend (USD)           | 15 -- 350      |
| `support_tickets`          | int   | Total support tickets filed           | 0 -- 15        |
| `usage_frequency`          | float | Sessions per month                    | 0.5 -- 60      |
| `satisfaction_score`       | float | Last survey score                     | 1.0 -- 10.0    |
| `days_since_last_activity` | int   | Days since last login                 | 0 -- 120       |

Actual extremes in the default dataset (seed 42) will be narrower; these are the
generator's clip bounds.

## Target

`churned` -- 1 if the customer churned, 0 otherwise. Baseline churn rate is
approximately 30%.

## Design Notes

The data contains deliberate non-linear patterns (e.g., both very new and very
long-tenured customers churn at higher rates than mid-tenure customers). Some
regions of feature space are intentionally sparse, so a GP fitted to this data
will naturally produce wider credible intervals there.

## Regenerating

```bash
python generate_churn.py               # defaults: 800 rows, seed 42
python generate_churn.py --n-rows 1200 --seed 99 --output custom.csv
python generate_churn.py --help        # all options
```

Requires `numpy` and `pandas`.
