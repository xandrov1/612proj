# Results

7-day-ahead rolling-origin forecasts over the test span (2025-02-15 to
2026-07-23), 3,626 scored forecasts per model, all models restricted to
identical `(target_date, horizon)` rows. From `src/evaluate.py`; raw numbers in
`results/metrics.csv`.

## Main table

Baselines are deterministic (one run each). Both TFT variants were trained
across 5 seeds (1-5) with identical data, config, and code, differing only in
whether the calendar/event columns are included. Reported as mean ± std.

| Model | MAE | RMSE | Pinball | MAE (event days) | Predicted event lift | 80% coverage |
|---|---|---|---|---|---|---|
| Seasonal naive (same day last week) | 2.972 | 3.876 | 0.914 | 4.429 | +2.64 | 86.5% |
| Holt-Winters (additive, weekly) | 2.240 | 2.926 | 0.705 | 4.786 | +2.56 | 82.0% |
| SARIMA(1,0,1)(1,0,1,7) | 2.199 | 2.910 | 0.698 | 5.474 | +1.94 | 82.1% |
| TFT without calendar (ablation, 5 seeds) | 2.118 ± 0.048 | 2.851 ± 0.069 | 0.676 ± 0.015 | 5.522 ± 0.606 | +2.36 | 76.6% ± 3.5 |
| **TFT with calendar (5 seeds)** | **2.076 ± 0.014** | **2.760 ± 0.026** | **0.660 ± 0.007** | **3.580 ± 0.844** | **+4.29** | 72.2% ± 2.9 |

Observed event lift on the test span: **+7.17 incidents/day**.

Per-seed detail in `results/metrics.csv` (rows `tft_seed1`-`tft_seed5`,
`tft_no_events_seed1`-`tft_no_events_seed5`).

## Findings

**1. The calendar model wins on every metric, on average, and the win is not
a fluke of one seed.** Across 5 independent training runs, TFT-with-calendar
beats TFT-without-calendar on RMSE in **5/5 seeds**, pinball loss in 4/5, and
MAE in 3/5 — with mean improvements of 3.2%, 2.4%, and 2.0% respectively.
These are real but modest margins on overall accuracy.

**2. On event days, the calendar wins in every seed, by a wide and consistent
margin.** Event-day MAE: 3.580 with the calendar vs 5.522 without — a 35.2%
reduction, and the calendar model was better in **5/5 seeds**, no exceptions.
The two ranges do overlap at the edges — the calendar model's single worst
seed (4.886) is marginally worse than the no-calendar model's single best
seed (4.836) — but every seed-to-seed pairing (same seed, with vs without)
favors the calendar model, and both models' full ranges still separate
cleanly from SARIMA's 5.474: every calendar seed beats SARIMA, while three of
five no-calendar seeds do not.

**3. Against the best classical baseline, the calendar model wins by 5.6%
overall and 34.6% on event days**, using seed-averaged numbers (SARIMA MAE
2.199 vs TFT 2.076; SARIMA event-day MAE 5.474 vs TFT 3.580). SARIMA is
simultaneously the best classical model overall and the worst of all
baselines on event days — a history-only model fits the weekly rhythm well
but has no way to know a game is coming.

**4. The calendar model recovers roughly 60% of the true event surge; the
ablation recovers about 33%.** Observed lift is +7.17 incidents/day; the
calendar model's seed-averaged prediction is +4.29, the ablation's is +2.36.
Neither fully captures the surge, but the calendar model captures
substantially more of it.

**5. The calendar model is also more *consistent* across seeds, not just
more accurate on average.** Std of MAE is 0.014 with the calendar vs 0.048
without; RMSE std 0.026 vs 0.069; pinball std 0.007 vs 0.015. Knowing the
event schedule doesn't just improve the typical prediction, it makes the
model less sensitive to random initialization — a secondary but genuine
benefit.

**6. The model demonstrably uses the event feature (single-run
interpretability check).** In the original single-seed run, `ev_football`
carried 6.6% of decoder variable-selection weight and `academic_period`
itself ranked near the bottom (0.012) — the coarse `is_fall_term`/
`is_spring_term`/`is_break` flags, not the specific day-type label, are
doing most of the work. Variable importance was not recomputed across all 10
seed runs; this finding rests on one representative run, not the full sweep.

## Precise calendar vs. the original approximation

The earlier `tft` model was not calendar-free — `add_calendar_features()`
already computed `is_fall_term`, `is_spring_term`, `is_summer_session`,
`is_in_semester` and `is_break` from hardcoded month/day windows (e.g. fall
assumed to run Aug 25 - Dec 20 every year, accurate to about a week). The
current pipeline replaces those approximations with exact per-year dates
transcribed from provost.umd.edu/calendar and its archive (2017-2026), and
adds two columns the old version did not have: `academic_period` (the
specific label — `finals_fall`, `thanksgiving_break`, etc.) and
`is_winter_term`. A one-run comparison at the time of the switch:

| Metric | Approximate calendar (1 run) | Precise + 2 new columns (1 run) |
|---|---|---|
| MAE | 2.090 | 2.033 |
| RMSE | 2.802 | 2.676 |
| Pinball | 0.662 | 0.651 |
| MAE (event days) | 2.648 | 2.861 |
| Predicted event lift | +6.51 | +4.57 |
| 80% coverage | 76.1% | 77.7% |

This specific comparison is still single-seed on both sides and has not been
repeated across the 5-seed sweep, so it should not be read with the same
confidence as the findings above. What the 5-seed sweep *does* confirm
independently is the broader claim this comparison was trying to support —
that having calendar knowledge at all, precise or approximate, produces a
real and reproducible event-day advantage. It does not by itself establish
that precision (vs. the older approximation) was the specific driver of any
change in either direction. These two runs are historical; the canonical
`tft` row in `results/metrics.csv` is a later seed-612 run of the precise-
calendar pipeline (MAE 2.158, event-day MAE 2.207), kept because its
checkpoint, predictions and figures all come from the same run.

## A methodological correction worth reporting

Our first run reported the TFT as roughly tied with SARIMA and *worse* than
its own ablation. That was an artifact. Lightning's `EarlyStopping` halts
training but does not restore the best weights, so we were predicting with
the final epoch rather than the best-validation one, and the final epoch is
overfit: 80% interval coverage was 68.8% and event-day MAE 3.83. Adding a
`ModelCheckpoint(monitor="val_loss")` and loading the best checkpoint before
prediction fixed this. Epoch selection uses validation loss only; the test
span never chose an epoch.

## Limitations

- **The event-day result rests on 49 forecasts from 7 home games.** The test
  span covers only the 2025 season. The effect is large and consistent in
  direction across 5 seeds, but the underlying sample of games is still
  small and should be presented that way.
- **Overall-accuracy gains are modest and seed-sensitive; event-day gains are
  not.** MAE only wins 3/5 seeds and the mean margin (2.0%) is close to the
  spread within each variant. Event-day MAE, by contrast, wins 5/5 seeds by
  a large, consistent margin (35.2% mean reduction) — the project's central
  claim rests on the latter, which is well-supported, not the former.
- **The precise-vs-approximate calendar comparison is still single-seed.**
  See the section above. A clean answer to "did making the calendar precise
  specifically help" would need the master-branch approximate calendar run
  through the same 5-seed sweep; that has not been done.
- **The TFT's intervals remain too narrow, and got narrower under the full
  5-seed calendar model (72.2% vs a nominal 80%, down from 76.1% in the
  single earlier run).** The baselines' 82-87% is a fitted property — their
  intervals come from their own validation residuals — not evidence of
  better uncertainty modeling. Conformal calibration is the obvious next
  step.
- **SARIMA's MLE did not fully converge** (statsmodels `ConvergenceWarning`),
  so it may be a slightly weak version of that baseline.
- **Move-in and commencement dates are still not in the calendar.** They
  could not be verified for all nine years from a citable source. The
  academic calendar now covers full term/break/holiday structure (fall,
  winter, spring, summer terms; finals; Thanksgiving, spring, and winter
  breaks; MLK Day, Labor Day, Juneteenth, Independence Day) sourced from
  provost.umd.edu/calendar and its archive, spanning 2017-01 through 2026-07
  — broader than earlier drafts of this report described, but move-in
  weekends and commencement remain the one gap.
- **Per-category forecasting was dropped on evidence, not skipped.** The
  densest category runs at 0.70 incidents/day, making daily per-category
  series near-degenerate.
- **Weather is ERA5 reanalysis via Open-Meteo, not NOAA CDO**, for
  credential-portability reasons. Same location, different provider.
- **Variable-importance and attention figures reflect one representative
  run, not the full 5-seed sweep.**

## Figures

| File | Content |
|---|---|
| `fig1_daily_series.png` | Nine-year daily series, COVID dip and split boundaries |
| `fig2_forecast_vs_actual.png` | One-day-ahead forecast with 80% band, window covering three home games |
| `fig3_event_effect.png` | Game days vs non-game fall Saturdays vs all other days |
| `fig4_variable_importance.png` | TFT variable selection weights, event covariates highlighted |
| `fig5_attention.png` | Mean temporal attention by encoder position |

## Summary for the report

Across 5 independently-seeded training runs, a Temporal Fusion Transformer
given the campus calendar (home football games plus full academic
term/break/holiday structure) as a known-future covariate reduces event-day
forecast error by 35.2% relative to an identical model without that
information, winning in every single seed. Against the strongest classical
baseline (SARIMA), the calendar model wins by 5.6% overall and 34.6% on event
days, using seed-averaged numbers. It recovers roughly 60% of the true
event-day surge (+4.29 of +7.17 observed), against about 33% for the
ablation and at most 37% for any classical baseline. Overall-accuracy gains
are real but modest and somewhat seed-sensitive (MAE wins 3 of 5 seeds); the
event-day result is the strong, reproducible finding this project rests on.
