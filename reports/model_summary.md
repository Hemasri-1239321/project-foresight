# Forecast Model Summary (D3)

- Forecast horizon: 6 weeks
- Backtest folds: 4 (rolling-origin, no leakage)
- **Overall WAPE — model: 0.222, seasonal-naive baseline: 0.294**
- Model beats baseline: **True**

## Per-fold results

|   fold | cutoff     |   wape_model |   wape_baseline |   n_rows |
|-------:|:-----------|-------------:|----------------:|---------:|
|      0 | 2024-03-12 |     0.194032 |        0.260241 |      672 |
|      1 | 2024-04-23 |     0.194452 |        0.266769 |      686 |
|      2 | 2024-06-04 |     0.188701 |        0.251544 |      698 |
|      3 | 2024-07-16 |     0.306043 |        0.394696 |      717 |