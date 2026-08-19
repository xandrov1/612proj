"""Live demo: forecast 7 days from a chosen origin with the trained TFT.

Loads the committed checkpoint (no training), feeds it the 90 days of history
before --origin, and predicts the following week as P10/P50/P90 ranges. Prints
the forecast next to what actually happened and pops a plot.

    .venv/bin/python src/demo.py --origin 2025-10-30

The default origin sits just before the Nov 1 2025 home football game, so the
forecast shows the model raising its range for game day a week in advance.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, set_seeds
from splits import load_daily
from train_tft import build_datasets

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origin", default="2025-10-30",
                    help="last day of known history (YYYY-MM-DD)")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint path (default results/tft_model.ckpt)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    cfg = load_config(None)
    set_seeds(cfg["seed"])
    enc, hor = cfg["model"]["encoder_days"], cfg["model"]["horizon_days"]

    daily = load_daily(cfg)
    origin = pd.Timestamp(args.origin)
    pos = daily.index[daily["date"] == origin]
    if len(pos) == 0:
        raise SystemExit(f"{args.origin} not in data "
                         f"({daily['date'].min().date()}..{daily['date'].max().date()})")
    pos = int(pos[0])
    if pos < enc or pos + hor >= len(daily):
        raise SystemExit(f"need {enc} days before and {hor} after {args.origin}")

    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

    ckpt = args.ckpt or str(Path(cfg["paths"]["results_dir"]) / "tft_model.ckpt")
    print(f"Loading {ckpt}")
    tft = TemporalFusionTransformer.load_from_checkpoint(ckpt, map_location="cpu")

    # Rebuild the training schema so encoders/normalizer match the checkpoint,
    # then carve out one window: 90 days of history, predict the next 7.
    training, *_ = build_datasets(daily, cfg, use_events=True)
    window = daily.iloc[pos - enc + 1 : pos + 1 + hor].copy()
    window["series"] = "umpd"
    from train_tft import KNOWN_CATEGORICALS
    for c in KNOWN_CATEGORICALS:
        window[c] = window[c].astype(str).astype("category")
    ds = TimeSeriesDataSet.from_dataset(training, window, predict=True,
                                        stop_randomization=True)
    raw = tft.predict(ds.to_dataloader(train=False, batch_size=1, num_workers=0),
                      mode="quantiles", return_x=True)
    q = np.asarray(raw.output)[0]  # (horizon, 3)

    future = daily.iloc[pos + 1 : pos + 1 + hor]
    print(f"\nForecast made on {origin.date()} for the next {hor} days:\n")
    print(f"{'date':<12}{'day':<5}{'P10':>6}{'P50':>6}{'P90':>6}{'actual':>8}  event")
    for i, (_, row) in enumerate(future.iterrows()):
        ev = "HOME FOOTBALL GAME" if row["ev_football"] == 1 else ""
        print(f"{str(row['date'].date()):<12}{row['date'].strftime('%a'):<5}"
              f"{q[i,0]:>6.1f}{q[i,1]:>6.1f}{q[i,2]:>6.1f}"
              f"{row['total_incidents']:>8.0f}  {ev}")

    if args.no_plot:
        return
    import matplotlib
    matplotlib.use("MacOSX" if sys.platform == "darwin" else "TkAgg")
    import matplotlib.pyplot as plt

    hist = daily.iloc[pos - 20 : pos + 1]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hist["date"], hist["total_incidents"], color="0.5", lw=1,
            marker=".", label="History")
    ax.plot(future["date"], future["total_incidents"], color="black", lw=1.5,
            marker="o", label="Actual")
    ax.plot(future["date"], q[:, 1], color="tab:blue", lw=2, marker="o",
            label="TFT median")
    ax.fill_between(future["date"], q[:, 0], q[:, 2], color="tab:blue",
                    alpha=0.25, label="P10-P90")
    for _, row in future[future["ev_football"] == 1].iterrows():
        ax.axvline(row["date"], color="tab:pink", lw=2, alpha=0.8)
        ax.text(row["date"], ax.get_ylim()[1] * 0.95, " home game",
                color="tab:pink", fontsize=9, va="top")
    ax.axvline(origin, color="0.3", ls="--", lw=1)
    ax.set_title(f"7-day forecast from {origin.date()}")
    ax.set_ylabel("Incidents per day")
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
