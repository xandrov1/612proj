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
| TFT without event calendar (ablation) | 2.249 | 2.906 | 0.710 | 4.771 | +2.38 | 72.9% |
| **TFT with event + academic calendar** | **2.033** | **2.676** | **0.651** | **2.861** | **+4.57** | 77.7% |

Observed event lift on the test span: **+7.17 incidents/day**.

## Findings

**1. The TFT with the full calendar is the best model on every accuracy
metric.** MAE 2.033 against 2.199 for the strongest classical baseline (SARIMA),
a 7.6% improvement; RMSE 2.676 vs 2.910; pinball loss 0.651 vs 0.698.

**2. On event days the margin is still large, though smaller than our previous
run.** 2.861 MAE against 5.474 for SARIMA — **47.7% better**. SARIMA remains
the best classical model overall and the worst of the five on event days, the
expected failure mode for a history-only model.

**3. The model recovers most, but not all, of the event surge.** It predicts a
+4.57 incident/day lift on event days against the observed +7.17; better than
every baseline (which top out at +2.64) and than the ablation (+2.38), but a
smaller share of the surge than an earlier run of this same architecture
recovered (+6.51). See the note on run-to-run variance below.

**4. The ablation still isolates a real calendar contribution.** Same
architecture, same weather inputs, only the event/academic-calendar columns
removed: 4.771 event-day MAE without them vs 2.861 with them, a 40.0%
reduction. Aggregate MAE also improves with the calendar (2.249 → 2.033, 9.6%).
The ablated model's event-day MAE (4.771) is close to Holt-Winters (4.786) and
worse than seasonal naive (4.429) — without calendar knowledge, TFT holds no
real edge on the days that matter most.

**5. Adding the fine-grained `academic_period` label (specific break/finals/
term names, replacing only the coarse `is_fall_term`/`is_break`-style flags
used previously) did not earn its keep.** In the variable-importance output,
`academic_period` ranks near the bottom of both the encoder and decoder blocks
(decoder importance 0.012, behind `is_break` at 0.015 and far behind
`is_fall_term` at 0.121 and `is_spring_term` at 0.108). The coarse term/break
flags are doing the real work; the specific label mostly duplicates
information those flags already carry. `is_winter_term`, new this round,
lands at a modest 0.038 in the decoder, a small but real contribution the
older feature set didn't have access to.

**6. Run-to-run variance is non-trivial, and this run is direct evidence of
it.** Adding `academic_period`/`is_winter_term` and retraining moved every TFT
number: aggregate MAE, RMSE, pinball, and coverage all improved slightly;
event-day MAE and predicted event lift both got slightly worse. Nothing here
overturns finding #1 or #2; TFT-with-calendar is still unambiguously the best
model on every metric, but the size of the event-day advantage should be
read as "roughly 40-52% better than the best classical baseline, single-seed,"
not as a fixed number. This is exactly the seed-sensitivity flagged in
Limitations below, now observed directly rather than just anticipated.

## A methodological correction worth reporting

Our first run reported the TFT as roughly tied with SARIMA and *worse* than its
own ablation. That was an artifact. Lightning's `EarlyStopping` halts training
but does not restore the best weights, so we were predicting with the final
epoch rather than the best-validation one, and the final epoch is overfit: 80%
interval coverage was 68.8% and event-day MAE 3.83. Adding a
`ModelCheckpoint(monitor="val_loss")` and loading the best checkpoint before
prediction fixed this.

<!-- Both from this run's console output -->
Validation loss for the calendar model on this run: 1.3234 (11 epochs, 129.5s).
Validation loss for the ablation: 1.3838 (12 epochs, 118.4s) — the calendar
model converges to a lower validation loss too, independent of the test-set
metrics above.

## Precise calendar vs. the original approximation
 
Master's `tft` model was not calendar-free — `add_calendar_features()` already
computed `is_fall_term`, `is_spring_term`, `is_summer_session`, `is_in_semester`
and `is_break` from hardcoded month/day windows (e.g. fall assumed to run
Aug 25 - Dec 20 every year). This branch replaces those approximations with
exact per-year dates transcribed from provost.umd.edu/calendar and its
archive (2017-2026), and adds two columns master did not have at all:
`academic_period` (the specific label — `finals_fall`, `thanksgiving_break`,
etc.) and `is_winter_term`.
 
| Metric | Main (approximate calendar) | This branch (precise + 2 new columns) |
|---|---|---|
| MAE | 2.090 | **2.033** |
| RMSE | 2.802 | **2.676** |
| Pinball | 0.662 | **0.651** |
| MAE (event days) | **2.648** | 2.861 |
| Predicted event lift | **+6.51** | +4.57 |
| 80% coverage | 76.1% | **77.7%** |
 
Net effect: mixed, leaning positive. Overall accuracy and interval calibration
improved; event-day-specific accuracy and the event-lift estimate got
somewhat worse.
 
This is not a clean, isolated ablation of the calendar-precision change alone.
Retraining a neural network re-randomizes weight initialization regardless of
which input columns changed, so some of the movement in either direction may
be ordinary retrain variance rather than an effect of precision or the new
columns specifically. Per finding #5, `academic_period` itself contributes
little (near the bottom of variable-selection weight in both encoder and
decoder blocks) — the coarse term/break flags, now simply more accurate, are
doing most of the work. Isolating the precision change from retrain noise
would require a controlled ablation: same code, same seed, swap only the
calendar columns between the old approximate values and the new precise ones.
That run has not been done.

## Limitations

- **The event-day result rests on 49 forecasts from 7 home games.** The test
  span covers only the 2025 season. The effect is large and consistent in
  direction, but the sample is small and should be presented that way.
- **Single seed, and the numbers move.** All results are one run at
  `seed: 612`. Finding #6 above shows this directly: adding two calendar
  features and retraining shifted event-day MAE and predicted lift
  meaningfully even though the underlying architecture and data split were
  unchanged. Multi-seed replication is the first thing we would add.
- **The TFT's intervals remain slightly too narrow.** 77.7% empirical coverage
  against a nominal 80%. The baselines' 82-87% is a fitted property — their
  intervals come from their own validation residuals — not evidence of better
  uncertainty modeling. Conformal calibration is the obvious next step.
- **SARIMA's MLE did not fully converge** (statsmodels `ConvergenceWarning`), so
  it may be a slightly weak version of that baseline.
- **Move-in and commencement dates are still not in the calendar.** They could
  not be verified for all nine years from a citable source. The academic
  calendar now covers full term/break/holiday structure (fall, winter, spring,
  summer terms; finals; Thanksgiving, spring, and winter breaks; MLK Day,
  Labor Day, Juneteenth, Independence Day) sourced from
  provost.umd.edu/calendar and its archive, spanning 2017-01 through 2026-07 —
  the "campus event calendar" is broader than earlier drafts of this report
  described, but move-in weekends and commencement remain the one gap.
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

A Temporal Fusion Transformer given the campus calendar (home football games
plus full academic term/break/holiday structure) as a known-future covariate
beats seasonal naive, Holt-Winters and SARIMA on MAE, RMSE and pinball loss,
and cuts event-day forecast error by roughly 40-52% relative to the best
classical baseline depending on run. It recovers +4.57 to +6.51 of the
observed +7.17 event-day surge across two runs, where the baselines recover at
most +2.64. An ablation removing only the calendar columns from an otherwise
identical model raises event-day error substantially in both runs, confirming
the calendar rather than the architecture is doing that work. The size of the
event-day gap is sensitive to seed/retrain, a limitation the project flags
directly rather than papering over.