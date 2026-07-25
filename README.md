# Forecasting daily police incident volume at UMD with a Temporal Fusion Transformer

MSML612 course project — Claude Belizaire, Andrew Liu, Alessandro Vivaldi

Forecasts daily UMPD incident counts for College Park seven days ahead, using
the campus event calendar as a *known-future* covariate. Benchmarked against a
seasonal naive forecast, Holt-Winters, and SARIMA. The question is whether a
model that can attend over a schedule of upcoming events beats the
history-only tools departments actually use — particularly on event days.

## Result

| Model | MAE | RMSE | Pinball | MAE (event days) |
|---|---|---|---|---|
| Seasonal naive | 2.972 | 3.876 | 0.914 | 4.429 |
| Holt-Winters | 2.240 | 2.926 | 0.705 | 4.786 |
| SARIMA(1,0,1)(1,0,1,7) | 2.199 | 2.910 | 0.698 | 5.474 |
| TFT, event calendar ablated | 2.112 | 2.857 | 0.682 | 5.030 |
| **TFT with event calendar** | **2.090** | **2.802** | **0.662** | **2.648** |

The TFT wins on every metric, and on event days it cuts error by 52% against
the best classical baseline. It recovers +6.51 of the observed +7.17
incident/day event-day surge; no baseline recovers more than +2.64. Removing
only the event columns from an otherwise identical model raises event-day error
by 47%, so the calendar and not the architecture is doing that work.

Caveat stated up front: the event-day figures rest on 49 forecasts from 7 home
games, and all numbers are a single seed. See [RESULTS.md](RESULTS.md).

## Reproduce everything with one command

Requires Python 3.11 (`pytorch-forecasting` 1.8 has no wheels for 3.13).

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python run_all.py --skip-scrape
```

`--skip-scrape` reuses the committed `data/umpd_incidents_raw.csv`. Drop it to
re-scrape `umpd.umd.edu` from scratch, which takes about two minutes of
deliberately rate-limited requests (1 s between month pages). The run ends by
printing `results/metrics.csv`.

Total runtime on an M-series Mac: roughly 12 minutes, dominated by the two TFT
training runs (~4 min each) and Holt-Winters' per-origin refitting (~100 s).

Every stage is also runnable on its own:

```bash
.venv/bin/python src/umpd_scraper.py      # scrape the incident log
.venv/bin/python src/fetch_weather.py     # daily weather covariates
.venv/bin/python src/build_events.py      # home football calendar
.venv/bin/python src/build_dataset.py     # daily modeling table
.venv/bin/python src/baselines.py         # seasonal naive, Holt-Winters, SARIMA
.venv/bin/python src/train_tft.py         # TFT with the event calendar
.venv/bin/python src/train_tft.py --no-events   # ablation control
.venv/bin/python src/evaluate.py          # metrics.csv + results_table.md
.venv/bin/python src/figures.py           # figures
```

All tunables live in `config.yaml`; there are no magic numbers in the scripts.
Seeds are fixed centrally in `src/config.py` (`seed: 612`).

## Data

| Source | What | Volume |
|---|---|---|
| [UMPD daily crime and incident logs](https://umpd.umd.edu/statistics-reports/daily-crime-and-incident-logs) | Primary incident records | 15,929 incidents, 2017-01-01 to 2026-07-23 |
| Wikipedia Maryland Terrapins season pages, 2017–2025 | Home football dates | 55 home games |
| Open-Meteo historical API (ERA5) at KCGS coordinates | Daily temp, precip, snow, wind | 3,491 days, no gaps |

The modeling table `data/daily_incidents.csv` has one row per calendar date
(3,491 days, zero-filled — 222 days genuinely had no incidents) and 35 columns.

Design decisions worth knowing:

- **`report_date`, not `date_occurred`.** `report_date` parses 100% clean;
  `date_occurred` has 52 unparseable values and backdated reports to 1986.
- **Total volume is the target, not per-category counts.** The proposal
  intended per-category forecasts. At this volume that is not viable: Theft is
  the densest single type at 0.70/day and everything below rank 10 is under
  0.1/day, so per-category daily series are almost always zero. Four coarse
  buckets are carried as descriptive series. See `src/build_dataset.py`.
- **COVID is modeled as an explicit level shift**, not left as noise: 2019
  averaged 5.13 incidents/day against 2.55 in 2020.
- **Weather is a past-observed covariate, not known-future.** Only the calendar
  is genuinely knowable in advance, and keeping that boundary honest is what
  makes the event comparison meaningful.
- **Weather comes from Open-Meteo, not NOAA CDO as proposed.** CDO requires a
  per-user API token, which cannot ship in a shared repo without leaking a
  credential and would break single-command reproduction. Same location
  (College Park Airport coordinates), different provider. See
  `src/fetch_weather.py`.
- **Move-in and commencement dates are absent.** We could not verify them for
  all nine years from a citable source, and inventing them would contaminate
  the covariate the whole claim rests on. The schema carries the columns.

### Why real game dates rather than a "fall Saturday" proxy

Measured, not assumed. The proxy captures only 45 of 55 home games, misses 10
(six Friday games, three August openers, one December game), and falsely flags
72 non-game fall Saturdays. The three groups separate cleanly:

| Day type | n | Mean incidents/day |
|---|---|---|
| Home football game | 55 | 10.85 |
| Non-game fall Saturday | 72 | 6.11 |
| All other days | 3,364 | 4.43 |
| *All non-game days (incl. fall Saturdays)* | *3,436* | *4.46* |

Using the real calendar raises the measured event lift from +76% (fall-Saturday
proxy) to **+143%** against all non-game days, or +145% against all other days
once non-game fall Saturdays are set aside. The report quotes +143%, the more
conservative of the two.

## Model

`src/train_tft.py` adapts the Temporal Fusion Transformer of Lim et al. (2021)
via the `pytorch-forecasting` implementation, cited per course policy. 90-day
encoder window, 7-day forecast horizon, quantile output at [0.1, 0.5, 0.9]
trained with `QuantileLoss`. 103k parameters.

The adaptation that matters is the covariate split. The TFT's defining property
is that it distinguishes inputs known in advance from inputs only observed, so
the event calendar goes in as `time_varying_known_categoricals` and the decoder
can attend to a home game seven days out. Incident history and weather are
`time_varying_unknown_reals`. This is the mechanism a history-only model
structurally cannot express.

**Ablation.** `--no-events` trains an identical architecture with identical
calendar and weather inputs and *only* the event columns removed, isolating the
contribution of the event calendar rather than comparing across model classes.

## Evaluation

Chronological split: earliest 70% train, next 15% validation, most recent 15%
test (test span begins 2025-02-15). Rolling-origin evaluation — every origin in
the test span produces a 7-day forecast, giving 3,626 scored forecasts per
model rather than one lucky window.

`src/evaluate.py` reduces all models to the intersection of their
`(target_date, horizon)` keys before scoring, so no model is advantaged by a
differently-shaped evaluation. Point-forecast baselines are given prediction
intervals from their own validation residuals so they can be scored on pinball
loss too; excluding them would have flattered the TFT.

Metrics: MAE, RMSE, pinball loss, MAE restricted to event days, predicted vs
observed event lift, empirical 80% interval coverage, and runtime.

See `results/metrics.csv` and `results/results_table.md` for numbers, and
`RESULTS.md` for the interpretation including where the model underperforms.

## Layout

```
config.yaml            all tunables and paths
run_all.py             one-command end-to-end pipeline
requirements.txt       pinned versions
REFERENCES.md          literature review and data/software citations
RESULTS.md             findings, including honest negative results
src/
  config.py            config loading + seeding
  umpd_scraper.py      incident log scraper
  fetch_weather.py     weather covariates
  build_events.py      event calendar (source-documented)
  build_dataset.py     daily modeling table
  splits.py            chronological splits + shared prediction contract
  baselines.py         seasonal naive, Holt-Winters, SARIMA
  train_tft.py         Temporal Fusion Transformer (+ --no-events ablation)
  evaluate.py          metrics.csv
  figures.py           figures
data/                  raw + processed data (committed for reproducibility)
results/               metrics, predictions, figures
```
