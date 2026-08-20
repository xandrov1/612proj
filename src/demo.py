"""Forecast 7 days from a chosen date with the trained TFT, no retraining.

    python src/demo.py --origin 2025-10-30

Default origin is just before the Nov 1 2025 home game, so the forecast shows
the model raising its range for game day.
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

logging.disable(logging.ERROR)  # keep library log noise out of the demo output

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

    def step(msg):
        print(f"{msg} ...", end=" ", flush=True)

    ckpt = args.ckpt or str(Path(cfg["paths"]["results_dir"]) / "tft_model.ckpt")
    step(f"[1/3] Loading trained model ({Path(ckpt).name})")
    tft = TemporalFusionTransformer.load_from_checkpoint(ckpt, map_location="cpu")
    print("done")

    step(f"[2/3] Building input window: {enc} days of history up to {origin.date()}")
    # rebuild the training dataset so encoders match the checkpoint
    training, *_ = build_datasets(daily, cfg, use_events=True)
    window = daily.iloc[pos - enc + 1 : pos + 1 + hor].copy()
    window["series"] = "umpd"
    from train_tft import KNOWN_CATEGORICALS
    for c in KNOWN_CATEGORICALS:
        window[c] = window[c].astype(str).astype("category")
    ds = TimeSeriesDataSet.from_dataset(training, window, predict=True,
                                        stop_randomization=True)
    print("done")

    step(f"[3/3] Forecasting the next {hor} days")
    raw = tft.predict(ds.to_dataloader(train=False, batch_size=1, num_workers=0),
                      mode="quantiles", return_x=True)
    q = np.asarray(raw.output)[0]  # (horizon, 3)
    print("done")

    future = daily.iloc[pos + 1 : pos + 1 + hor]
    headers = ["date", "day", "P10", "P50", "P90", "actual", "event"]
    rows = []
    for i, (_, row) in enumerate(future.iterrows()):
        ev = "HOME FOOTBALL GAME" if row["ev_football"] == 1 else ""
        rows.append([str(row["date"].date()), row["date"].strftime("%a"),
                     f"{q[i,0]:.1f}", f"{q[i,1]:.1f}", f"{q[i,2]:.1f}",
                     f"{row['total_incidents']:.0f}", ev])
    widths = [max(len(h), *(len(r[j]) for r in rows)) for j, h in enumerate(headers)]
    right = {2, 3, 4, 5}  # numeric columns
    def line(l, m, x):
        return l + m.join("─" * (w + 2) for w in widths) + x
    def fmt(cells):
        out = []
        for j, c in enumerate(cells):
            out.append(" " + (c.rjust(widths[j]) if j in right else c.ljust(widths[j])) + " ")
        return "│" + "│".join(out) + "│"

    print(f"\nForecast made on {origin.date()}:\n")
    print(line("┌", "┬", "┐"))
    print(fmt(headers))
    print(line("├", "┼", "┤"))
    for r_ in rows:
        print(fmt(r_))
    print(line("└", "┴", "┘"))

    if args.no_plot:
        return
    import matplotlib
    matplotlib.use("MacOSX" if sys.platform == "darwin" else "TkAgg")
    import matplotlib.pyplot as plt

    hist = daily.iloc[pos - 20 : pos + 1]
    # include the origin point so history and actual connect without a gap
    actual = daily.iloc[pos : pos + 1 + hor]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hist["date"], hist["total_incidents"], color="0.5", lw=1.2,
            marker=".", label="History")
    ax.plot(actual["date"], actual["total_incidents"], color="black", lw=1.5,
            marker="o", ms=4, label="Actual")
    # anchor the forecast at the last known point so it grows out of history
    last = daily.iloc[pos]["total_incidents"]
    fdates = [origin] + list(future["date"])
    ax.plot(fdates, np.concatenate([[last], q[:, 1]]), color="tab:blue", lw=2,
            marker="o", ms=4, label="TFT median")
    ax.fill_between(fdates, np.concatenate([[q[0, 0]], q[:, 0]]),
                    np.concatenate([[q[0, 2]], q[:, 2]]), color="tab:blue",
                    alpha=0.2, lw=0, label="P10-P90 range")
    for _, row in future[future["ev_football"] == 1].iterrows():
        ax.axvline(row["date"], color="tab:pink", lw=2, alpha=0.8)
        ax.text(row["date"], ax.get_ylim()[1] * 0.95, " home game",
                color="tab:pink", fontsize=9, va="top")
    ax.axvline(origin, color="0.3", ls="--", lw=1)
    ax.set_xlim(hist["date"].iloc[0], future["date"].iloc[-1] + pd.Timedelta(hours=12))
    ax.set_title(f"7-day forecast from {origin.date()}")
    ax.set_ylabel("Incidents per day")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
