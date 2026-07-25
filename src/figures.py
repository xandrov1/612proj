"""
Stage 7: figures for the report, written to results/.

  fig1_daily_series.png       full nine-year daily series with the COVID dip
  fig2_forecast_vs_actual.png test-window forecast with the 80% interval shaded,
                              chosen to span a home football Saturday
  fig3_event_effect.png       incident distribution on game days vs comparable
                              non-game days -- the novelty claim in one panel
  fig4_variable_importance.png TFT encoder/decoder variable importances
  fig5_attention.png          mean attention by encoder position
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config
from splits import chronological_split, load_daily

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight",
})
COLORS = {"actual": "#222222", "tft": "#0072B2", "baseline": "#D55E00",
          "event": "#CC79A7", "band": "#0072B2"}


def fig_daily_series(daily, cfg, out: Path):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(daily["date"], daily["total_incidents"], lw=0.4,
            color=COLORS["actual"], alpha=0.45, label="Daily count")
    roll = daily["total_incidents"].rolling(28, center=True).mean()
    ax.plot(daily["date"], roll, lw=1.8, color=COLORS["tft"],
            label="28-day rolling mean")

    cs, ce = pd.Timestamp(cfg["data"]["covid_start"]), pd.Timestamp(cfg["data"]["covid_end"])
    ax.axvspan(cs, ce, color="grey", alpha=0.16, lw=0)
    ymax = daily["total_incidents"].max()
    ax.annotate("COVID-19 campus closure", xy=(cs + (ce - cs) / 2, ymax * 0.93),
                ha="center", fontsize=8.5, color="#444444")

    n_train, n_val_end = chronological_split(
        daily, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    for pos, lab in [(n_train, "train/val"), (n_val_end, "val/test")]:
        ax.axvline(daily["date"].iloc[pos], color="#888888", ls="--", lw=1)
        ax.annotate(lab, xy=(daily["date"].iloc[pos], ymax * 0.55), rotation=90,
                    fontsize=7.5, color="#666666", ha="right", va="top")

    ax.set_xlabel("Date")
    ax.set_ylabel("Incidents per day")
    ax.set_title("UMPD daily incident volume, 2017-2026 "
                 f"(n={daily['total_incidents'].sum():,} incidents over {len(daily):,} days)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def _pick_window(preds, daily, span_days=45):
    """Choose a test window containing a home football game, if one exists."""
    events = set(daily.loc[daily["ev_any"] == 1, "date"])
    h1 = preds[preds["horizon"] == 1].sort_values("target_date")
    hits = [d for d in h1["target_date"] if d in events]
    centre = hits[len(hits) // 2] if hits else h1["target_date"].iloc[len(h1) // 2]
    lo = centre - pd.Timedelta(days=span_days // 2)
    hi = centre + pd.Timedelta(days=span_days // 2)
    return h1[(h1["target_date"] >= lo) & (h1["target_date"] <= hi)], centre, bool(hits)


def fig_forecast_vs_actual(pred_dir, daily, out: Path):
    tft_path = pred_dir / "tft.csv"
    if not tft_path.exists():
        print("  [skip] fig2: tft.csv missing")
        return
    tft = pd.read_csv(tft_path, parse_dates=["origin_date", "target_date"])
    win, centre, had_event = _pick_window(tft, daily)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(win["target_date"], win["q10"], win["q90"],
                    color=COLORS["band"], alpha=0.22, lw=0,
                    label="TFT 80% interval (q10-q90)")
    ax.plot(win["target_date"], win["q50"], color=COLORS["tft"], lw=1.7,
            label="TFT median forecast")
    ax.plot(win["target_date"], win["actual"], color=COLORS["actual"], lw=1.2,
            marker="o", ms=2.6, label="Actual")

    sn = pred_dir / "seasonal_naive.csv"
    if sn.exists():
        b = pd.read_csv(sn, parse_dates=["target_date"])
        b = b[(b["horizon"] == 1) & b["target_date"].isin(win["target_date"])]
        ax.plot(b["target_date"], b["q50"], color=COLORS["baseline"], lw=1.1,
                ls="--", label="Seasonal naive")

    events = daily.loc[(daily["ev_any"] == 1)
                       & daily["date"].isin(win["target_date"]), "date"]
    for i, d in enumerate(events):
        ax.axvline(d, color=COLORS["event"], lw=1.6, alpha=0.85,
                   label="Home football game" if i == 0 else None)

    ax.set_xlabel("Date")
    ax.set_ylabel("Incidents per day")
    ax.set_title("One-day-ahead forecast vs actual over a test window"
                 + (" containing a home football game" if had_event else ""))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def fig_event_effect(daily, out: Path):
    """Game days vs non-game fall Saturdays vs all other days."""
    game = daily.loc[daily["ev_football"] == 1, "total_incidents"]
    fall_sat = daily.loc[(daily["is_fall_saturday"] == 1) & (daily["ev_football"] == 0),
                         "total_incidents"]
    other = daily.loc[(daily["ev_football"] == 0) & (daily["is_fall_saturday"] == 0),
                      "total_incidents"]
    groups = [
        (f"Home game\n(n={len(game)})", game, COLORS["event"]),
        (f"Non-game fall Sat\n(n={len(fall_sat)})", fall_sat, "#999999"),
        (f"All other days\n(n={len(other)})", other, "#BBBBBB"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6),
                                   gridspec_kw={"width_ratios": [1.1, 1]})
    # `tick_labels` replaced the old `labels` kwarg in matplotlib 3.9+.
    bp = ax1.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups],
                     patch_artist=True, widths=0.6, showfliers=False)
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(g[2])
        patch.set_alpha(0.75)
    for m in bp["medians"]:
        m.set_color("black")
    ax1.set_ylabel("Incidents per day")
    ax1.set_title("Incident volume by day type")

    means = [g[1].mean() for g in groups]
    bars = ax2.bar([g[0] for g in groups], means, color=[g[2] for g in groups], alpha=0.85)
    for bar, m in zip(bars, means):
        ax2.annotate(f"{m:.2f}", xy=(bar.get_x() + bar.get_width() / 2, m),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax2.set_ylabel("Mean incidents per day")
    lift = means[0] / means[2] - 1
    ax2.set_title(f"Mean volume ({lift * 100:+.0f}% on game days)")
    fig.suptitle("The event signal the model is asked to learn", y=1.02, fontsize=10)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def fig_variable_importance(results_dir: Path, out: Path):
    path = results_dir / "tft_variable_importance.csv"
    if not path.exists():
        print("  [skip] fig4: tft_variable_importance.csv missing")
        return
    vi = pd.read_csv(path)
    blocks = [b for b in ("encoder_variables", "decoder_variables") if b in set(vi["block"])]
    if not blocks:
        print("  [skip] fig4: no encoder/decoder importances")
        return

    fig, axes = plt.subplots(1, len(blocks), figsize=(5.6 * len(blocks), 4.2))
    axes = np.atleast_1d(axes)
    for ax, block in zip(axes, blocks):
        sub = vi[vi["block"] == block].nlargest(12, "importance").iloc[::-1]
        is_event = sub["variable"].str.startswith("ev_") | (sub["variable"] == "is_fall_saturday")
        ax.barh(sub["variable"], sub["importance"] * 100,
                color=[COLORS["event"] if e else COLORS["tft"] for e in is_event],
                alpha=0.88)
        ax.set_xlabel("Importance (% of block total)")
        ax.set_title(block.replace("_", " ").title())
    fig.suptitle("TFT variable selection weights (event covariates highlighted)",
                 y=1.01, fontsize=10)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def fig_attention(results_dir: Path, out: Path):
    path = results_dir / "tft_attention.csv"
    if not path.exists():
        print("  [skip] fig5: tft_attention.csv missing")
        return
    att = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(att["position"], att["attention"], color=COLORS["tft"], lw=1.5)
    ax.fill_between(att["position"], 0, att["attention"], color=COLORS["tft"], alpha=0.2)
    for lag in (-7, -14, -21, -28):
        if lag >= att["position"].min():
            ax.axvline(lag, color="#999999", ls=":", lw=0.9)
    ax.set_xlabel("Encoder position relative to forecast origin (days)")
    ax.set_ylabel("Mean attention")
    ax.set_title("TFT temporal attention (dotted lines mark weekly lags)")
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    daily = load_daily(cfg)

    print("Figures:")
    fig_daily_series(daily, cfg, results_dir / "fig1_daily_series.png")
    fig_forecast_vs_actual(pred_dir, daily, results_dir / "fig2_forecast_vs_actual.png")
    fig_event_effect(daily, results_dir / "fig3_event_effect.png")
    fig_variable_importance(results_dir, results_dir / "fig4_variable_importance.png")
    fig_attention(results_dir, results_dir / "fig5_attention.png")


if __name__ == "__main__":
    main()
