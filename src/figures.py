"""Figures for the report, written to results/.

  fig1  nine-year daily series with the COVID dip
  fig2  test-window forecast, 80% interval shaded, spanning a home game
  fig3  game days vs comparable non-game days
  fig4  TFT encoder/decoder variable importances
  fig5  mean attention by encoder position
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
          "event": "#CC79A7", "band": "#0072B2",
          "note": "#444444", "muted": "#666666", "rule": "#888888",
          "grey1": "#999999", "grey2": "#BBBBBB", "ink": "black"}

# Slide deck is dark, so --dark redraws on a transparent background with
# brightened lines. Same data, same code paths, only the palette changes.
DARK = {"actual": "#F2F2F2", "tft": "#4FC3F7", "baseline": "#FFAB4A",
        "event": "#F48FB1", "band": "#4FC3F7",
        "note": "#D5D5D5", "muted": "#B4B4B4", "rule": "#A0A0A0",
        "grey1": "#9E9E9E", "grey2": "#6D6D6D", "ink": "white"}


def apply_theme(dark: bool) -> None:
    if not dark:
        return
    COLORS.update(DARK)
    fg, muted, bg = "#EAEAEA", "#9E9E9E", "#262626"
    plt.rcParams.update({
        "savefig.transparent": False, "font.size": 10,
        "text.color": fg, "axes.labelcolor": fg, "axes.titlecolor": fg,
        "axes.edgecolor": muted, "xtick.color": fg, "ytick.color": fg,
        "grid.color": muted, "grid.alpha": 0.25,
        "figure.facecolor": bg, "axes.facecolor": bg,
        "legend.facecolor": bg, "legend.edgecolor": muted,
        "legend.framealpha": 1.0, "legend.labelcolor": fg,
    })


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
                ha="center", fontsize=8.5, color=COLORS["note"])

    n_train, n_val_end = chronological_split(
        daily, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    for pos, lab in [(n_train, "train/val"), (n_val_end, "val/test")]:
        ax.axvline(daily["date"].iloc[pos], color=COLORS["rule"], ls="--", lw=1)
        ax.annotate(lab, xy=(daily["date"].iloc[pos], ymax * 0.55), rotation=90,
                    fontsize=7.5, color=COLORS["muted"], ha="right", va="top")

    ax.set_xlabel("Date")
    ax.set_ylabel("Incidents per day")
    ax.set_title("UMPD daily incident volume, 2017-2026 "
                 f"(n={daily['total_incidents'].sum():,} incidents over {len(daily):,} days)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def _pick_window(preds, daily, span_days=45):
    """Pick a test window containing a home game, if one exists."""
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
    # Below the axes: in-plot legends land on top of the event spikes.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4,
              fontsize=8, frameon=False)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def fig_event_effect(daily, out: Path):
    """Game days vs non-game fall Saturdays vs everything else."""
    game = daily.loc[daily["ev_football"] == 1, "total_incidents"]
    fall_sat = daily.loc[(daily["is_fall_saturday"] == 1) & (daily["ev_football"] == 0),
                         "total_incidents"]
    other = daily.loc[(daily["ev_football"] == 0) & (daily["is_fall_saturday"] == 0),
                      "total_incidents"]
    groups = [
        (f"Home game\n(n={len(game)})", game, COLORS["event"]),
        (f"Non-game fall Sat\n(n={len(fall_sat)})", fall_sat, COLORS["grey1"]),
        (f"All other days\n(n={len(other)})", other, COLORS["grey2"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6),
                                   gridspec_kw={"width_ratios": [1.1, 1]})
    # `labels` became `tick_labels` in matplotlib 3.9.
    bp = ax1.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups],
                     patch_artist=True, widths=0.6, showfliers=False)
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(g[2])
        patch.set_alpha(0.75)
    for m in bp["medians"]:
        m.set_color(COLORS["ink"])
    for part in ("whiskers", "caps"):
        for line in bp[part]:
            line.set_color(COLORS["actual"])
    ax1.set_ylabel("Incidents per day")
    ax1.set_title("Incident volume by day type")

    means = [g[1].mean() for g in groups]
    bars = ax2.bar([g[0] for g in groups], means, color=[g[2] for g in groups],
                   alpha=0.85, width=0.62)
    for bar, m in zip(bars, means):
        ax2.annotate(f"{m:.2f}", xy=(bar.get_x() + bar.get_width() / 2, m),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax2.set_ylabel("Mean incidents per day")
    ax2.tick_params(axis="x", labelsize=8)
    # Against all non-game days, matching the figure quoted in the README.
    non_game = daily.loc[daily["ev_football"] == 0, "total_incidents"].mean()
    lift = means[0] / non_game - 1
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

    fig, axes = plt.subplots(1, len(blocks), figsize=(5.6 * len(blocks), 4.2),
                             gridspec_kw={"wspace": 0.42})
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
            ax.axvline(lag, color=COLORS["rule"], ls=":", lw=0.9)
    ax.set_xlabel("Encoder position relative to forecast origin (days)")
    ax.set_ylabel("Mean attention")
    ax.set_title("TFT temporal attention (dotted lines mark weekly lags)")
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def fig_loss_curve(results_dir: Path, out: Path):
    hist = pd.read_csv(results_dir / "tft_loss_curve.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(hist["epoch"], hist["train_loss"], color=COLORS["tft"], lw=1.6,
            marker="o", ms=3.5, label="Training loss")
    ax.plot(hist["epoch"], hist["val_loss"], color=COLORS["baseline"], lw=1.6,
            marker="o", ms=3.5, label="Validation loss")
    best = hist["val_loss"].idxmin()
    ax.axvline(hist.loc[best, "epoch"], color=COLORS["rule"], ls="--", lw=1)
    ax.annotate(f"best checkpoint\n(epoch {hist.loc[best, 'epoch']:.0f})",
                (hist.loc[best, "epoch"], hist.loc[best, "val_loss"]),
                textcoords="offset points", xytext=(8, 12), fontsize=8,
                color=COLORS["muted"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Quantile loss")
    ax.set_title("TFT training and validation loss")
    ax.legend()
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dark", action="store_true",
                    help="transparent background, light text, for the slide deck")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    apply_theme(args.dark)
    out_dir = results_dir / "dark" if args.dark else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = load_daily(cfg)

    print(f"Figures -> {out_dir.name}/" if args.dark else "Figures:")
    fig_daily_series(daily, cfg, out_dir / "fig1_daily_series.png")
    fig_forecast_vs_actual(pred_dir, daily, out_dir / "fig2_forecast_vs_actual.png")
    fig_event_effect(daily, out_dir / "fig3_event_effect.png")
    fig_variable_importance(results_dir, out_dir / "fig4_variable_importance.png")
    fig_attention(results_dir, out_dir / "fig5_attention.png")
    fig_loss_curve(results_dir, out_dir / "fig6_loss_curve.png")


if __name__ == "__main__":
    main()
