"""
Stage 4: benchmark forecasters.

Two baselines, both evaluated with the same rolling-origin protocol as the
neural models:

  seasonal_naive -- prediction for day t+h is the observed count at t+h-7
                    ("same day last week"). For h in 1..7 the referenced day is
                    always at or before the origin, so no future leaks in.
  holt_winters   -- additive Holt-Winters with weekly seasonality, refit on a
                    rolling trailing window at each origin.
  sarimax        -- SARIMA(1,0,1)(1,0,1,7), fit once on train+val then advanced
                    with append(refit=False), which is the efficient standard
                    way to run a fixed-parameter state-space model forward.

Both point forecasters get prediction intervals from their own validation
residuals so they can be scored on pinball loss alongside the quantile models.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, set_seeds
from splits import (
    PRED_COLUMNS,
    chronological_split,
    load_daily,
    residual_quantiles_by_horizon,
    rolling_origins,
    write_predictions,
)

warnings.filterwarnings("ignore")  # statsmodels convergence chatter


def seasonal_naive_point(series: np.ndarray, origin_pos: int, horizon: int, period: int):
    """Same-day-last-week forecast for h = 1..horizon."""
    return [series[origin_pos + h - period] for h in range(1, horizon + 1)]


def holt_winters_point(series: np.ndarray, origin_pos: int, horizon: int,
                       period: int, window: int = 730):
    """Refit additive Holt-Winters on the trailing `window` days and forecast."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    start = max(0, origin_pos + 1 - window)
    history = series[start:origin_pos + 1].astype(float)
    # Additive (not multiplicative) seasonality: the series contains true zeros,
    # which multiplicative seasonality cannot represent.
    model = ExponentialSmoothing(
        history, trend="add", seasonal="add", seasonal_periods=period,
        initialization_method="estimated",
    ).fit(optimized=True)
    return list(np.asarray(model.forecast(horizon), dtype=float))


def _collect(series, positions, dates, horizon, point_fn):
    """Run a point forecaster over origins, returning a long-format frame."""
    recs = []
    for origin_pos in positions:
        preds = point_fn(origin_pos)
        for h in range(1, horizon + 1):
            tgt = origin_pos + h
            recs.append({
                "origin_date": dates[origin_pos],
                "target_date": dates[tgt],
                "horizon": h,
                "actual": float(series[tgt]),
                "point": float(preds[h - 1]),
            })
    return pd.DataFrame(recs)


def _finalize(df_val: pd.DataFrame, df_test: pd.DataFrame, quantiles) -> list:
    """Calibrate intervals on validation residuals, apply to test forecasts."""
    df_val = df_val.assign(error=df_val["actual"] - df_val["point"])
    offsets = residual_quantiles_by_horizon(df_val, quantiles)

    rows = []
    for _, r in df_test.iterrows():
        off = offsets.get(int(r["horizon"]), {q: 0.0 for q in quantiles})
        qs = [max(0.0, r["point"] + off[q]) for q in quantiles]
        qs = sorted(qs)  # enforce monotone quantiles after clipping at zero
        rows.append([
            r["origin_date"], r["target_date"], int(r["horizon"]), r["actual"],
            qs[0], qs[1], qs[2],
        ])
    return rows


def run_baseline(name, daily, cfg, point_fn_factory):
    """Fit on val for calibration, forecast the test span, write predictions."""
    horizon = cfg["model"]["horizon_days"]
    quantiles = cfg["model"]["quantiles"]
    n_train, n_val_end = chronological_split(
        daily, cfg["split"]["train_frac"], cfg["split"]["val_frac"]
    )
    series = daily[cfg["model"]["target"]].to_numpy()
    dates = daily["date"].dt.strftime("%Y-%m-%d").to_numpy()

    point_fn = point_fn_factory(series)
    t0 = time.perf_counter()

    val_origins = [p for p in rolling_origins(daily, n_train, horizon) if p < n_val_end - horizon]
    test_origins = list(rolling_origins(daily, n_val_end, horizon))

    df_val = _collect(series, val_origins, dates, horizon, point_fn)
    df_test = _collect(series, test_origins, dates, horizon, point_fn)
    rows = _finalize(df_val, df_test, quantiles)

    elapsed = time.perf_counter() - t0
    out = Path(cfg["paths"]["predictions_dir"]) / f"{name}.csv"
    write_predictions(rows, str(out), horizon)
    print(f"  {name}: {len(rows):,} forecasts from {len(test_origins):,} origins "
          f"in {elapsed:.1f}s -> {out.name}")
    return elapsed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-sarimax", action="store_true",
                    help="skip the slowest baseline when short on time")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seeds(cfg["seed"])
    daily = load_daily(cfg)
    period = cfg["baselines"]["seasonal_period"]
    horizon = cfg["model"]["horizon_days"]
    timings = {}

    print(f"Baselines over {len(daily):,} days, horizon {horizon}, period {period}")

    timings["seasonal_naive"] = run_baseline(
        "seasonal_naive", daily, cfg,
        lambda s: (lambda pos: seasonal_naive_point(s, pos, horizon, period)),
    )

    timings["holt_winters"] = run_baseline(
        "holt_winters", daily, cfg,
        lambda s: (lambda pos: holt_winters_point(s, pos, horizon, period)),
    )

    if not args.skip_sarimax:
        timings["sarimax"] = run_sarimax(daily, cfg)

    pd.DataFrame(
        [{"model": k, "fit_predict_seconds": round(v, 2)} for k, v in timings.items()]
    ).to_csv(Path(cfg["paths"]["results_dir"]) / "baseline_timings.csv", index=False)


def run_sarimax(daily, cfg):
    """SARIMA fit once on train+val, then advanced origin by origin."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    horizon = cfg["model"]["horizon_days"]
    quantiles = cfg["model"]["quantiles"]
    period = cfg["baselines"]["seasonal_period"]
    n_train, n_val_end = chronological_split(
        daily, cfg["split"]["train_frac"], cfg["split"]["val_frac"]
    )
    series = daily[cfg["model"]["target"]].to_numpy().astype(float)
    dates = daily["date"].dt.strftime("%Y-%m-%d").to_numpy()

    t0 = time.perf_counter()
    # Parameters are estimated on training data only; the test span is never
    # used to choose them.
    base = SARIMAX(
        series[:n_train], order=(1, 0, 1), seasonal_order=(1, 0, 1, period),
        trend="c", enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    print(f"  sarimax: fitted on {n_train:,} train days in {time.perf_counter() - t0:.1f}s")

    def forecast_at(res, origin_pos):
        return list(np.asarray(res.forecast(horizon), dtype=float))

    # Walk forward: extend the state with observed data, never refitting.
    recs_val, recs_test = [], []
    res = base
    for origin_pos in range(n_train - 1, len(daily) - horizon):
        if origin_pos > n_train - 1:
            res = res.append(series[origin_pos:origin_pos + 1], refit=False)
        preds = forecast_at(res, origin_pos)
        # Bucket exactly as run_baseline does, so every model is scored on an
        # identical set of (origin, horizon) pairs. Origins in the gap between
        # the two windows are advanced through but not scored.
        if origin_pos >= n_val_end - 1:
            bucket = recs_test
        elif origin_pos < n_val_end - horizon:
            bucket = recs_val
        else:
            continue
        for h in range(1, horizon + 1):
            tgt = origin_pos + h
            bucket.append({
                "origin_date": dates[origin_pos], "target_date": dates[tgt],
                "horizon": h, "actual": float(series[tgt]),
                "point": float(preds[h - 1]),
            })

    rows = _finalize(pd.DataFrame(recs_val), pd.DataFrame(recs_test), quantiles)
    elapsed = time.perf_counter() - t0
    out = Path(cfg["paths"]["predictions_dir"]) / "sarimax.csv"
    write_predictions(rows, str(out), horizon)
    print(f"  sarimax: {len(rows):,} forecasts in {elapsed:.1f}s -> {out.name}")
    return elapsed


if __name__ == "__main__":
    main()
