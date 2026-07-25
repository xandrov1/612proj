"""Chronological splits and the shared prediction/metric contract.

Every model -- baseline or neural -- writes its forecasts to
`results/predictions/<model>.csv` with identical columns:

    origin_date, target_date, horizon, actual, q10, q50, q90

`evaluate.py` then scores every file the same way, so no model gets an
advantage from a differently-shaped evaluation. Point-forecast models simply
set all three quantile columns from their residual distribution.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRED_COLUMNS = ["origin_date", "target_date", "horizon", "actual", "q10", "q50", "q90"]


def load_daily(cfg) -> pd.DataFrame:
    daily = pd.read_csv(cfg["data"]["daily_csv"], parse_dates=["date"])
    return daily.sort_values("date").reset_index(drop=True)


def chronological_split(daily: pd.DataFrame, train_frac: float, val_frac: float):
    """Earliest train_frac / next val_frac / remainder test, by time order.

    Returns integer boundary positions (n_train, n_val_end) rather than copies
    so callers can slice with the encoder context that precedes each split.
    """
    n = len(daily)
    n_train = int(n * train_frac)
    n_val_end = int(n * (train_frac + val_frac))
    return n_train, n_val_end


def split_frames(daily: pd.DataFrame, train_frac: float, val_frac: float):
    n_train, n_val_end = chronological_split(daily, train_frac, val_frac)
    return (
        daily.iloc[:n_train].copy(),
        daily.iloc[n_train:n_val_end].copy(),
        daily.iloc[n_val_end:].copy(),
    )


def rolling_origins(daily: pd.DataFrame, test_start_pos: int, horizon: int):
    """Yield forecast origins whose full `horizon` window lies in the test span.

    An origin is the last day of known history; the model predicts
    origin+1 .. origin+horizon. Origins run so that every predicted day falls
    at or after test_start_pos, giving a rolling-origin evaluation rather than
    a single lucky window.
    """
    n = len(daily)
    first_origin = max(test_start_pos - 1, 0)
    for origin_pos in range(first_origin, n - horizon):
        yield origin_pos


def write_predictions(rows, path: str, horizon: int) -> pd.DataFrame:
    """Validate and persist a prediction table."""
    df = pd.DataFrame(rows, columns=PRED_COLUMNS)
    if df.empty:
        raise ValueError(f"no predictions produced for {path}")
    if not df["horizon"].between(1, horizon).all():
        raise ValueError("horizon values outside 1..H")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def residual_quantiles_by_horizon(errors: pd.DataFrame, quantiles) -> dict:
    """Empirical residual quantiles per horizon, fitted on validation only.

    Point-forecast baselines have no native uncertainty. Rather than exclude
    them from the pinball-loss comparison (which would flatter the neural
    model), we give them calibrated intervals from their own validation
    residuals -- the standard fix, and the fairest available benchmark.
    """
    out = {}
    for h, grp in errors.groupby("horizon"):
        out[int(h)] = {q: float(np.quantile(grp["error"], q)) for q in quantiles}
    return out
