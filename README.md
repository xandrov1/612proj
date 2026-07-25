# Forecasting UMPD incident volume with a Temporal Fusion Transformer

MSML612 — Claude Belizaire, Andrew Liu, Alessandro Vivaldi

Forecasts daily police incident counts at UMD seven days out. The point is that
the model gets the campus event calendar as an input it knows *in advance*, so it
can see a home football game coming. Baselines only get history.

## Results

| Model | MAE | RMSE | Pinball | MAE on event days |
|---|---|---|---|---|
| Seasonal naive | 2.97 | 3.88 | 0.914 | 4.43 |
| Holt-Winters | 2.24 | 2.93 | 0.705 | 4.79 |
| SARIMA(1,0,1)(1,0,1,7) | 2.20 | 2.91 | 0.698 | 5.47 |
| TFT, event calendar removed | 2.11 | 2.86 | 0.682 | 5.03 |
| **TFT with event calendar** | **2.09** | **2.80** | **0.662** | **2.65** |

The TFT wins everywhere, and on event days it cuts error by 52% against the best
classical baseline. Removing only the event columns from the same model raises
event-day error by 47%, so it's the calendar doing the work, not the architecture.

Caveat: event-day numbers come from 49 forecasts over 7 games, single seed. More
in [RESULTS.md](RESULTS.md).

## Run it

Needs Python 3.11 (`pytorch-forecasting` has no 3.13 wheels).

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python run_all.py --skip-scrape
```

About 12 minutes on an M-series Mac. `--skip-scrape` uses the committed CSV;
drop it to re-scrape the site. Ends by printing `results/metrics.csv`.

Stages run on their own too:

```bash
.venv/bin/python src/umpd_scraper.py     # scrape incidents
.venv/bin/python src/fetch_weather.py    # weather
.venv/bin/python src/build_events.py     # football calendar
.venv/bin/python src/build_dataset.py    # daily table
.venv/bin/python src/baselines.py        # 3 baselines
.venv/bin/python src/train_tft.py        # TFT
.venv/bin/python src/train_tft.py --no-events   # ablation
.venv/bin/python src/evaluate.py         # metrics
.venv/bin/python src/figures.py          # figures (--dark for slides)
```

Settings live in `config.yaml`. Seed is 612, set in `src/config.py`.

## Data

| Source | What | Size |
|---|---|---|
| [UMPD daily crime logs](https://umpd.umd.edu/statistics-reports/daily-crime-and-incident-logs) | Incidents | 15,929, Jan 2017 – Jul 2026 |
| Wikipedia Maryland Terrapins season pages | Home games | 55 |
| Open-Meteo (ERA5) at KCGS | Temp, precip, snow, wind | 3,491 days |

`data/daily_incidents.csv` is one row per day: 3,491 days, 35 columns, zero-filled
(222 days really had no incidents).

Decisions worth knowing:

- **`report_date`, not `date_occurred`.** `date_occurred` has 52 unparseable
  values and backdated reports to 1986. Nothing was dropped.
- **Total volume only, not per-category.** The proposal wanted per-category. Theft
  is the densest type at 0.70/day and everything past rank 10 is under 0.1/day, so
  those series are almost all zeros. Four coarse buckets are kept as descriptive
  columns.
- **COVID is an explicit level shift.** 2019 averaged 5.13/day, 2020 averaged 2.55.
- **Weather is past-observed, not known-future.** Only the calendar is genuinely
  knowable ahead of time, and keeping that line honest is the whole comparison.
- **Weather from Open-Meteo, not NOAA CDO.** CDO needs a per-user token, which
  can't ship in a shared repo. Same location, different provider.
- **No move-in or commencement dates.** We couldn't verify them for all nine years
  from a citable source, and making them up would poison the main covariate.

### Why real game dates instead of "fall Saturday"

A fall-Saturday proxy catches 45 of 55 games, misses 10, and wrongly flags 72
Saturdays with no game. The groups separate cleanly:

| Day type | n | Mean/day |
|---|---|---|
| Home game | 55 | 10.85 |
| Non-game fall Saturday | 72 | 6.11 |
| Everything else | 3,364 | 4.43 |

Real dates put the event lift at **+143%** against all non-game days, versus +76%
for the proxy.

## Model

`src/train_tft.py` adapts the Temporal Fusion Transformer (Lim et al., 2021) via
`pytorch-forecasting`. 90-day encoder, 7-day horizon, quantiles [0.1, 0.5, 0.9]
with `QuantileLoss`, 103k parameters.

The part that matters: the event calendar goes in as
`time_varying_known_categoricals`, so the decoder can attend to a game seven days
out. Incidents and weather are `time_varying_unknown_reals`. A history-only model
can't express that.

`--no-events` trains the identical architecture with only the event columns
removed, which isolates the calendar's contribution.

## Evaluation

Chronological 70/15/15 split, test starts 2025-02-15. Every origin in the test
span makes a 7-day forecast — 3,626 scored forecasts per model. `src/evaluate.py`
trims all models to the same `(target_date, horizon)` keys so nothing gets an
easier set of rows. Point baselines get intervals from their own validation
residuals so pinball loss is fair to them too.

Numbers in `results/metrics.csv`; interpretation and limitations in
[RESULTS.md](RESULTS.md); sources in [REFERENCES.md](REFERENCES.md).

## Layout

```
config.yaml        settings
run_all.py         whole pipeline
src/               scraper, dataset, baselines, TFT, evaluation, figures
data/              raw + processed (committed so it reproduces)
results/           metrics, predictions, figures (dark/ for slides)
```
