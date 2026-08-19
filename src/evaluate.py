"""Score every model on identical rows and write results/metrics.csv.

Metrics follow the proposal's validation plan: MAE and RMSE on the median,
pinball loss on the interval, MAE restricted to event days, predicted vs
observed event lift, 80% interval coverage, and runtime.

Models are first reduced to the intersection of their (target_date, horizon)
keys. Any trimming is printed rather than done silently.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config
from splits import load_daily

# Baselines first, then the neural models.
MODEL_ORDER = ["seasonal_naive", "holt_winters", "sarimax", "tft_no_events", "tft"]
DISPLAY_NAMES = {
    "seasonal_naive": "Seasonal naive (same day last week)",
    "holt_winters": "Holt-Winters (additive, weekly)",
    "sarimax": "SARIMA(1,0,1)(1,0,1,7)",
    "tft_no_events": "TFT without event calendar (ablation)",
    "tft": "TFT with event calendar",
}


def pinball_loss(actual, quantile_preds: dict) -> float:
    """Mean pinball loss, averaged over the predicted quantiles."""
    losses = []
    for q, pred in quantile_preds.items():
        diff = actual - pred
        losses.append(np.maximum(q * diff, (q - 1) * diff))
    return float(np.mean(losses))


def load_predictions(pred_dir: Path) -> dict:
    out = {}
    for path in sorted(pred_dir.glob("*.csv")):
        df = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
        out[path.stem] = df
    return out


def align_models(preds: dict) -> tuple[dict, list]:
    """Restrict all models to the shared (target_date, horizon) keys."""
    keyed = {
        name: set(zip(df["target_date"], df["horizon"])) for name, df in preds.items()
    }
    common = set.intersection(*keyed.values()) if keyed else set()

    notes = []
    for name, keys in keyed.items():
        dropped = len(keys - common)
        if dropped:
            notes.append(f"{name}: {dropped} rows outside the shared window (trimmed)")

    aligned = {}
    for name, df in preds.items():
        mask = [k in common for k in zip(df["target_date"], df["horizon"])]
        aligned[name] = df.loc[mask].sort_values(["target_date", "horizon"]).reset_index(drop=True)
    return aligned, notes


def score(name: str, df: pd.DataFrame, event_dates: set, quantiles, timings: dict) -> dict:
    actual = df["actual"].to_numpy(dtype=float)
    median = df["q50"].to_numpy(dtype=float)
    err = actual - median

    qmap = {quantiles[0]: df["q10"].to_numpy(float),
            quantiles[1]: df["q50"].to_numpy(float),
            quantiles[2]: df["q90"].to_numpy(float)}

    is_event = df["target_date"].isin(event_dates).to_numpy()
    n_event = int(is_event.sum())

    row = {
        "model": name,
        "display_name": DISPLAY_NAMES.get(name, name),
        "n_forecasts": len(df),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "pinball_loss": pinball_loss(actual, qmap),
        "coverage_80pct": float(np.mean((actual >= df["q10"]) & (actual <= df["q90"]))),
        "n_event_forecasts": n_event,
    }

    if n_event:
        row["mae_event_days"] = float(np.mean(np.abs(err[is_event])))
        row["mae_non_event_days"] = float(np.mean(np.abs(err[~is_event])))
        row["bias_event_days"] = float(np.mean(err[is_event]))
        # Does the model reproduce the observed jump?
        obs_lift = float(actual[is_event].mean() - actual[~is_event].mean())
        pred_lift = float(median[is_event].mean() - median[~is_event].mean())
        row["observed_event_lift"] = obs_lift
        row["predicted_event_lift"] = pred_lift
        row["event_lift_error"] = pred_lift - obs_lift
    else:
        for k in ["mae_event_days", "mae_non_event_days", "bias_event_days",
                  "observed_event_lift", "predicted_event_lift", "event_lift_error"]:
            row[k] = np.nan

    t = timings.get(name, {})
    row["train_seconds"] = t.get("train_seconds", t.get("fit_predict_seconds", np.nan))
    row["inference_seconds"] = t.get("inference_seconds", np.nan)
    row["parameters"] = t.get("parameters", np.nan)
    return row


def load_timings(results_dir: Path) -> dict:
    timings = {}
    bt = results_dir / "baseline_timings.csv"
    if bt.exists():
        for _, r in pd.read_csv(bt).iterrows():
            timings[r["model"]] = {"fit_predict_seconds": r["fit_predict_seconds"]}
    for path in results_dir.glob("*_timings.csv"):
        if path.name == "baseline_timings.csv":
            continue
        for _, r in pd.read_csv(path).iterrows():
            timings[r["model"]] = r.drop(labels=["model"]).to_dict()
    return timings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = Path(cfg["paths"]["predictions_dir"])

    preds = load_predictions(pred_dir)
    if not preds:
        raise SystemExit(f"no prediction files in {pred_dir}; run the models first")

    daily = load_daily(cfg)
    event_dates = set(daily.loc[daily["ev_any"] == 1, "date"])
    quantiles = cfg["model"]["quantiles"]

    aligned, notes = align_models(preds)
    for n in notes:
        print(f"  [align] {n}")
    n_rows = {k: len(v) for k, v in aligned.items()}
    print(f"  scoring {len(aligned)} models on {list(n_rows.values())[0]:,} shared forecasts")

    timings = load_timings(results_dir)
    rows = [score(name, df, event_dates, quantiles, timings)
            for name, df in aligned.items()]

    metrics = pd.DataFrame(rows)
    metrics["_order"] = metrics["model"].apply(
        lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER)
    )
    metrics = metrics.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    out = Path(cfg["paths"]["metrics_csv"])
    # Keep rows for models whose prediction files aren't present locally (the
    # 5-seed sweep runs); otherwise a re-run silently drops them.
    if out.exists():
        prior = pd.read_csv(out)
        kept = prior[~prior["model"].isin(metrics["model"])]
        if len(kept):
            print(f"  keeping {len(kept)} prior rows without local predictions "
                  f"({', '.join(kept['model'])})")
            metrics = pd.concat([metrics, kept], ignore_index=True)
    metrics.to_csv(out, index=False)
    print(f"\nWrote {out}")

    show = ["model", "mae", "rmse", "pinball_loss", "mae_event_days",
            "coverage_80pct", "event_lift_error"]
    print(metrics[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    _write_markdown_table(metrics, results_dir / "results_table.md", quantiles)


def _write_markdown_table(metrics: pd.DataFrame, path: Path, quantiles):
    """Markdown table for the report."""
    lines = [
        "### Forecast accuracy, 7-day horizon, rolling origin over the test span",
        "",
        "| Model | MAE | RMSE | Pinball | MAE (event days) | 80% coverage |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in metrics.iterrows():
        ev = "n/a" if pd.isna(r["mae_event_days"]) else f"{r['mae_event_days']:.3f}"
        lines.append(
            f"| {r['display_name']} | {r['mae']:.3f} | {r['rmse']:.3f} | "
            f"{r['pinball_loss']:.3f} | {ev} | {r['coverage_80pct'] * 100:.1f}% |"
        )
    lines += [
        "",
        f"Quantiles: {quantiles}. Lower is better for MAE, RMSE and pinball loss; "
        f"80% coverage should sit near 80%.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
