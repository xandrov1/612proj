### Forecast accuracy, 7-day horizon, rolling origin over the test span

| Model | MAE | RMSE | Pinball | MAE (event days) | 80% coverage |
|---|---|---|---|---|---|
| Seasonal naive (same day last week) | 2.972 | 3.876 | 0.914 | 4.429 | 86.5% |
| Holt-Winters (additive, weekly) | 2.240 | 2.925 | 0.705 | 4.786 | 82.0% |
| SARIMA(1,0,1)(1,0,1,7) | 2.199 | 2.910 | 0.698 | 5.474 | 82.1% |
| TFT without event calendar (ablation) | 2.177 | 2.830 | 0.693 | 4.119 | 72.4% |
| TFT with event calendar | 2.200 | 2.925 | 0.708 | 3.829 | 68.8% |

Quantiles: [0.1, 0.5, 0.9]. Lower is better for MAE, RMSE and pinball loss; 80% coverage should sit near 80%.
