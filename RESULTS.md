# Results

7-day-ahead rolling-origin forecasts over the test span (2025-02-15 to
2026-07-23), 3,626 scored forecasts per model, all models restricted to
identical `(target_date, horizon)` rows. From `src/evaluate.py`; raw numbers in
`results/metrics.csv`.

## Main table

| Model | MAE | RMSE | Pinball | MAE (event days) | Predicted event lift | 80% coverage |
|---|---|---|---|---|---|---|
| Seasonal naive (same day last week) | 2.972 | 3.876 | 0.914 | 4.429 | +2.64 | 86.5% |
| Holt-Winters (additive, weekly) | 2.240 | 2.926 | 0.705 | 4.786 | +2.56 | 82.0% |
| SARIMA(1,0,1)(1,0,1,7) | 2.199 | 2.910 | 0.698 | 5.474 | +1.94 | 82.1% |
| TFT without event calendar (ablation) | 2.112 | 2.857 | 0.682 | 5.030 | +2.83 | 74.2% |
| **TFT with event calendar** | **2.090** | **2.802** | **0.662** | **2.648** | **+6.51** | 76.1% |

Observed event lift on the test span: **+7.17 incidents/day**.

## Findings

**1. The TFT with the event calendar is the best model on every accuracy
metric.** MAE 2.090 against 2.199 for the strongest classical baseline (SARIMA),
a 5.0% improvement; RMSE 2.802 vs 2.910; pinball loss 0.662 vs 0.698.

**2. On event days the margin is large.** 2.648 MAE against 4.429 for seasonal
naive, 4.786 for Holt-Winters and 5.474 for SARIMA — **51.6% better** than
SARIMA. SARIMA is simultaneously the best classical model overall and the worst
of all five on event days, which is exactly the failure mode a history-only
model should show: it fits the weekly rhythm well and has no way to know a game
is coming.

**3. The model recovers most of the event surge.** It predicts a +6.51
incident/day lift on event days against the observed +7.17, an error of only
−0.66. Every other model is off by −4.3 to −5.2. This is the event-impact
measurement the proposal set out to build, and it is the result that most
directly supports the novelty claim.

**4. The ablation isolates the calendar's contribution.** An identical
architecture with identical calendar and weather inputs, and only the event
columns removed, gets 5.030 MAE on event days against 2.648 with them — the
calendar cuts event-day error by **47.3%**. It also improves aggregate MAE by
1.0% (2.112 → 2.090). The ablated TFT still lands in baseline territory on event
days (5.030, only marginally ahead of SARIMA's 5.474 and behind seasonal
naive's 4.429), so without the calendar the transformer holds no real advantage
where it matters most. The architecture alone is not what produces the event-day
result.

Validation loss agrees independently of the test set: 1.4162 with the calendar
against 1.4567 without.

**5. The model demonstrably uses the event feature.** `ev_any` carries 6.6% of
decoder variable-selection weight. When the event columns are removed, the model
piles that weight onto `is_in_semester` (13.1% → 26.1%) and `time_idx` (8.4% →
14.0%), falling back on coarse seasonal regularities to approximate what the
schedule was stating directly.

## A methodological correction worth reporting

Our first run reported the TFT as roughly tied with SARIMA and *worse* than its
own ablation. That was an artifact. Lightning's `EarlyStopping` halts training
but does not restore the best weights, so we were predicting with the final
epoch rather than the best-validation one, and the final epoch is overfit: 80%
interval coverage was 68.8% and event-day MAE 3.83. Adding a
`ModelCheckpoint(monitor="val_loss")` and loading the best checkpoint before
prediction produced every number above. Epoch selection uses validation loss
only; the test span never chose an epoch.

## Limitations

- **The event-day result rests on 49 forecasts from 7 home games.** The test
  span covers only the 2025 season. The effect is large and consistent in
  direction, but the sample is small and should be presented that way.
- **Single seed.** All numbers are one run at `seed: 612`. The event-day gaps
  are large enough to be unlikely to vanish, but the 1.0% aggregate gap over the
  ablation is well within plausible seed noise. Multi-seed replication is the
  first thing we would add.
- **The TFT's intervals remain slightly too narrow.** 76.1% empirical coverage
  against a nominal 80%, improved from 68.8% but not calibrated. The baselines'
  82-87% is a fitted property — their intervals come from their own validation
  residuals — not evidence of better uncertainty modeling. Conformal calibration
  is the obvious next step.
- **SARIMA's MLE did not fully converge** (statsmodels `ConvergenceWarning`), so
  it may be a slightly weak version of that baseline.
- **Only football is in the calendar.** Move-in and commencement dates could not
  be verified for all nine years from a citable source, so the "campus event
  calendar" is narrower than the proposal described.
- **Per-category forecasting was dropped on evidence, not skipped.** The densest
  category runs at 0.70 incidents/day, making daily per-category series
  near-degenerate.
- **Weather is ERA5 reanalysis via Open-Meteo, not NOAA CDO**, for
  credential-portability reasons. Same location, different provider.

## Figures

| File | Content |
|---|---|
| `fig1_daily_series.png` | Nine-year daily series, COVID dip and split boundaries |
| `fig2_forecast_vs_actual.png` | One-day-ahead forecast with 80% band, window covering three home games |
| `fig3_event_effect.png` | Game days vs non-game fall Saturdays vs all other days |
| `fig4_variable_importance.png` | TFT variable selection weights, event covariates highlighted |
| `fig5_attention.png` | Mean temporal attention by encoder position |

## Summary for the report

A Temporal Fusion Transformer given the campus event calendar as a known-future
covariate beats seasonal naive, Holt-Winters and SARIMA on MAE, RMSE and pinball
loss, and cuts event-day forecast error by 52% relative to the best classical
baseline (2.65 vs 5.47 MAE). It recovers +6.51 of the observed +7.17 event-day
surge where the baselines recover at most +2.64. An ablation removing only the
event columns from an otherwise identical model raises event-day error by 47%,
confirming the calendar rather than the architecture is doing that work.
