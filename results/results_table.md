### Forecast accuracy, 7-day horizon, rolling origin over the test span

| Model | MAE | RMSE | Pinball | MAE (event days) | 80% coverage |
|---|---|---|---|---|---|
| Seasonal naive (same day last week) | 2.972 | 3.876 | 0.914 | 4.429 | 86.5% |
| Holt-Winters (additive, weekly) | 2.240 | 2.925 | 0.705 | 4.786 | 82.0% |
| SARIMA(1,0,1)(1,0,1,7) | 2.199 | 2.910 | 0.698 | 5.474 | 82.1% |
| TFT without event calendar (ablation) | 2.249 | 2.906 | 0.710 | 4.771 | 72.9% |
| TFT with event calendar | 2.033 | 2.676 | 0.651 | 2.861 | 77.7% |
| tft_no_events_seed1 | 2.126 | 2.875 | 0.687 | 4.836 | 73.7% |
| tft_no_events_seed2 | 2.190 | 2.958 | 0.691 | 5.976 | 75.9% |
| tft_no_events_seed3 | 2.080 | 2.792 | 0.674 | 4.882 | 75.0% |
| tft_no_events_seed4 | 2.124 | 2.831 | 0.674 | 6.009 | 75.7% |
| tft_no_events_seed5 | 2.067 | 2.797 | 0.653 | 5.905 | 82.6% |
| tft_seed1 | 2.079 | 2.773 | 0.656 | 3.832 | 75.2% |
| tft_seed2 | 2.080 | 2.789 | 0.654 | 2.895 | 73.1% |
| tft_seed3 | 2.085 | 2.744 | 0.656 | 3.484 | 74.1% |
| tft_seed4 | 2.053 | 2.725 | 0.661 | 2.804 | 67.9% |
| tft_seed5 | 2.085 | 2.771 | 0.672 | 4.886 | 70.6% |

Quantiles: [0.1, 0.5, 0.9]. Lower is better for MAE, RMSE and pinball loss; 80% coverage should sit near 80%.
