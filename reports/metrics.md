# Backtest results

Rolling-origin backtest: for every month, each model is retrained on all
earlier months only and forecasts the next month's average modal price.

Selected model (lowest validation MAE): **ensemble**

- `MAE_vs_naive` < 1 means better than "same price as last month".
- `direction_hit_rate`: share of months with a >5% move where the model got the direction (up/down) right.
- `MAE_on_big_moves`: error in months where the price moved more than 10%.

## Validation (2024)

| model | MAE | RMSE | MAPE_% | MAE_vs_naive | direction_hit_rate | MAE_on_big_moves |
|---|---|---|---|---|---|---|
| ensemble | 535.31 | 1020.389 | 11.392 | 0.944 | 0.654 | 1086.427 |
| lightgbm_l1 | 546.278 | 1058.728 | 11.62 | 0.963 | 0.618 | 1160.961 |
| xgboost_l1 | 546.779 | 1053.748 | 11.67 | 0.964 | 0.661 | 1118.063 |
| random_forest | 554.379 | 1046.118 | 11.791 | 0.977 | 0.626 | 1126.712 |
| naive | 567.281 | 1122.562 | 12.097 | 1.0 | 0.0 | 1306.708 |
| ridge | 568.794 | 1099.835 | 11.945 | 1.003 | 0.642 | 1051.169 |
| xgboost | 571.327 | 1116.864 | 12.068 | 1.007 | 0.638 | 1159.857 |
| lightgbm | 577.078 | 1089.345 | 12.136 | 1.017 | 0.638 | 1148.356 |
| seasonal_naive | 720.732 | 1215.287 | 15.771 | 1.271 | 0.276 | 1237.502 |

## Test (2025)

| model | MAE | RMSE | MAPE_% | MAE_vs_naive | direction_hit_rate | MAE_on_big_moves |
|---|---|---|---|---|---|---|
| lightgbm_l1 | 388.725 | 641.356 | 10.609 | 0.972 | 0.588 | 817.034 |
| xgboost_l1 | 398.702 | 653.406 | 10.759 | 0.997 | 0.558 | 787.09 |
| naive | 399.989 | 718.336 | 10.737 | 1.0 | 0.0 | 921.334 |
| ensemble | 402.108 | 660.852 | 10.777 | 1.005 | 0.594 | 790.462 |
| xgboost | 408.165 | 653.52 | 11.131 | 1.02 | 0.533 | 786.955 |
| random_forest | 421.719 | 682.504 | 11.291 | 1.054 | 0.57 | 812.808 |
| lightgbm | 422.643 | 700.521 | 11.26 | 1.057 | 0.552 | 803.188 |
| ridge | 441.922 | 743.295 | 11.501 | 1.105 | 0.582 | 765.432 |
| seasonal_naive | 702.818 | 1258.793 | 17.201 | 1.757 | 0.303 | 969.637 |

## 80% prediction range (ensemble, test period)

- Actual price inside the range: **80.2%** of 313 forecasts
- Average width: 34.7% of the forecast
