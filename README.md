# Forecasting UMPD incident volume with a Temporal Fusion Transformer

MSML612 final project — Claude Belizaire, Andrew Liu, Alessandro Vivaldi

Predicts daily UMD police incident counts 7 days ahead. The TFT gets the campus
calendar (home football games, term dates) as a known-future input; the
baselines only see past counts. Full writeup in [RESULTS.md](RESULTS.md).

## Quick start

Requires Python 3.11.

1. Create the environment and install dependencies:

   ```bash
   ./setup.sh          # Windows: setup.bat
   ```

2. Reproduce the reported results from the trained model that ships in `results/` (about a minute, no training):

   ```bash
   .venv/bin/python run_all.py --pretrained
   ```

   Writes `results/metrics.csv` and the figures, including the loss curve (`results/fig6_loss_curve.png`).

3. Run the demo, a 7-day forecast around a home football game:

   ```bash
   .venv/bin/python src/demo.py
   ```

4. To retrain the model from scratch instead (about 12 minutes):

   ```bash
   .venv/bin/python run_all.py --skip-scrape
   ```

   Drop `--skip-scrape` to re-scrape the UMPD site first. GPU training isn't
   bit-deterministic, so retrained numbers move a little but stay inside the
   seed spread below.

## Results

| Model | MAE | RMSE | Pinball | MAE on event days |
|---|---|---|---|---|
| Seasonal naive | 2.97 | 3.88 | 0.914 | 4.43 |
| Holt-Winters | 2.24 | 2.93 | 0.705 | 4.79 |
| SARIMA(1,0,1)(1,0,1,7) | 2.20 | 2.91 | 0.698 | 5.47 |
| TFT, calendar removed (5 seeds) | 2.12 ± 0.05 | 2.85 ± 0.07 | 0.676 ± 0.015 | 5.52 ± 0.61 |
| **TFT with calendar (5 seeds)** | **2.08 ± 0.01** | **2.76 ± 0.03** | **0.660 ± 0.007** | **3.58 ± 0.84** |

3,626 rolling-origin test forecasts per model. The calendar model beats SARIMA by
35% on event days and beats its own ablation in all 5 seeds. Loss curve:
`results/fig6_loss_curve.png`.

## Layout

```
setup.sh / setup.bat   create .venv and install requirements
run_all.py             whole pipeline (--pretrained, --skip-scrape)
config.yaml            every setting (split, encoder/horizon, TFT hyperparameters, seed)
src/                   one script per stage: scrape, weather, events, calendar, dataset,
                       baselines, train_tft (--no-events = ablation), evaluate, figures, demo
data/                  raw + processed CSVs, committed so it runs offline
results/               metrics.csv, predictions/, trained checkpoints, figures (dark/ for slides)
```

Data: 15,929 incidents from the UMPD daily crime log (Jan 2017 – Jul 2026), 55
home football games, Open-Meteo weather, and the provost's academic calendar,
as one row per day (3,491 days). Sources in [REFERENCES.md](REFERENCES.md).
