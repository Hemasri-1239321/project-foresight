# Forecast Model Summary (D3)

- Forecast horizon: 6 weeks
- Backtest folds: 4 (rolling-origin, no leakage)
- **Overall WAPE — model: 0.195, seasonal-naive baseline: 0.257**
- Model beats baseline: **True**

## Per-fold results

|   fold | cutoff     |   wape_model |   wape_baseline |   n_rows |
|-------:|:-----------|-------------:|----------------:|---------:|
|      0 | 2024-03-05 |     0.19221  |        0.263471 |      672 |
|      1 | 2024-04-16 |     0.207055 |        0.265107 |      683 |
|      2 | 2024-05-28 |     0.195563 |        0.255424 |      695 |
|      3 | 2024-07-09 |     0.185717 |        0.244165 |      715 |