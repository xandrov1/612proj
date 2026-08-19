# Forecasting UMPD incident volume with a Temporal Fusion Transformer

MSML612 interim project — Claude Belizaire, Andrew Liu, Alessandro Vivaldi

Predicts how many police incidents UMD will have each day for the next week. The
model gets the campus event calendar as an input it knows ahead of time, so it can
see a home football game coming. The baselines only get past counts.

## Results

Both TFT variants were trained on 5 seeds; baselines are deterministic.

| Model | MAE | RMSE | Pinball | MAE on event days |
|---|---|---|---|---|
| Seasonal naive | 2.97 | 3.88 | 0.914 | 4.43 |
| Holt-Winters | 2.24 | 2.93 | 0.705 | 4.79 |
| SARIMA(1,0,1)(1,0,1,7) | 2.20 | 2.91 | 0.698 | 5.47 |
| TFT, calendar removed (5 seeds) | 2.12 ± 0.05 | 2.85 ± 0.07 | 0.676 ± 0.015 | 5.52 ± 0.61 |
| **TFT with calendar (5 seeds)** | **2.08 ± 0.01** | **2.76 ± 0.03** | **0.660 ± 0.007** | **3.58 ± 0.84** |

On event days the calendar model beats the best classical baseline by 35% and beats
its own no-calendar ablation in all 5 seed pairings, so the calendar is doing the
work rather than the architecture. Per-seed numbers and the full breakdown are in
[RESULTS.md](RESULTS.md).

## Running it

Python 3.11 (`pytorch-forecasting` has no 3.13 wheels).

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python run_all.py --skip-scrape
```

Takes about 12 minutes on an M-series Mac and prints `results/metrics.csv` at the
end. `--skip-scrape` uses the CSV in `data/`; drop it to re-scrape UMPD. GPU
training isn't bit-deterministic, so TFT numbers vary a little run to run —
within the seed spread in the table above; the ranking doesn't change.

Individual stages:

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
.venv/bin/python src/demo.py             # 7-day forecast from any date, no retraining
```

Settings are in `config.yaml`. The 5-seed sweep behind the reported TFT numbers is
`src/run_seed_sweep.bat` (or run `train_tft.py --seed N --name tft_seedN` and the
`--no-events` twin for seeds 1-5, then `evaluate.py`).

## Data

15,929 incidents from the [UMPD daily crime logs](https://umpd.umd.edu/statistics-reports/daily-crime-and-incident-logs),
Jan 2017 through Jul 2026, plus 55 home football games from Wikipedia season pages
daily weather from Open-Meteo at College Park Airport, and an exact per-year academic
calendar (term dates, breaks, finals) transcribed from provost.umd.edu
(`src/build_academic_calendar.py` — its output CSV is committed, so `run_all.py`
doesn't need to re-run it). `data/daily_incidents.csv` is one row per day —
3,491 days, 38 columns, zero-filled on the 222 days with no incidents.

A few choices worth knowing about:

- Days are bucketed by `report_date`, not `date_occurred`, which has 52 unparseable
  values and backdated reports going to 1986. Nothing was dropped.
- We forecast total volume, not per-category. Theft is the densest single type at
  0.70/day and everything past rank 10 is under 0.1/day, so those series are mostly
  zeros. The four coarse buckets stay as descriptive columns.
- COVID is an explicit level shift: 2019 averaged 5.13 incidents/day, 2020 averaged 2.55.
- Weather is past-observed, not known-future. Only the calendar is genuinely knowable
  in advance, and keeping that honest is the whole point of the comparison.
- Weather comes from Open-Meteo rather than NOAA CDO, which needs a per-user API
  token we can't commit. Same location.
- No move-in or commencement dates — we couldn't find a citable source covering all
  nine years, and guessing would corrupt the covariate the whole project rests on.

We use real game dates rather than a "fall Saturday" proxy because the proxy misses
10 games and wrongly flags 72 Saturdays. Home games average 10.85 incidents/day,
non-game fall Saturdays 6.11, everything else 4.43 — so real dates put the event
lift at +143% instead of +76%.

## Model and evaluation

`src/train_tft.py` adapts the Temporal Fusion Transformer (Lim et al., 2021) using
`pytorch-forecasting`: 90-day encoder, 7-day horizon, quantiles [0.1, 0.5, 0.9] with
`QuantileLoss`, 103k parameters. The event calendar goes in as
`time_varying_known_categoricals` so the decoder can attend to a game a week out;
incidents and weather are `time_varying_unknown_reals`. `--no-events` retrains the
identical architecture with the event columns removed.

Split is chronological 70/15/15 with test starting 2025-02-15. Every origin in the
test span produces a 7-day forecast, giving 3,626 scored forecasts per model.
`src/evaluate.py` trims all models to the same `(target_date, horizon)` keys so no
model gets an easier set of rows, and gives the point baselines intervals from their
own validation residuals so pinball loss is fair to them.

Interpretation and limitations in [RESULTS.md](RESULTS.md), sources in
[REFERENCES.md](REFERENCES.md).

## Layout

```
config.yaml        settings
run_all.py         whole pipeline
src/               scraper, dataset, baselines, TFT, evaluation, figures
data/              raw + processed (committed so it reproduces)
results/           metrics, predictions, figures (dark/ for slides)
```
