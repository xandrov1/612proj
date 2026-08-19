"""Temporal Fusion Transformer for daily incident volume.

Adapted from Lim et al. (2021) via pytorch-forecasting. 90-day encoder, 7-day
horizon, quantile output at [0.1, 0.5, 0.9].

The adaptation that matters: the event calendar goes in as known-future, so the
decoder can attend to a home game a week out. Weather and incident history are
observed-only. A history-only model cannot express that distinction.

Lim, B., Arik, S. O., Loeff, N., & Pfister, T. (2021). Temporal Fusion
Transformers for interpretable multi-horizon time series forecasting.
International Journal of Forecasting, 37(4), 1748-1764.
"""
import argparse
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, set_seeds
from splits import chronological_split, load_daily, write_predictions
from pytorch_forecasting.data import NaNLabelEncoder

warnings.filterwarnings("ignore")

# Known in advance: what a dispatcher actually has in hand a week out.
KNOWN_REALS = [
    "time_idx", "day_of_year", "week_of_year", "covid_recovery",
]
KNOWN_CATEGORICALS = [
    "day_of_week", "month", "is_weekend", "is_fall_term", "is_spring_term",
    "is_summer_session", "is_winter_term", "is_in_semester", "is_break", "is_covid", "academic_period",
    "ev_football", "ev_move_in", "ev_commencement", "ev_any", "is_fall_saturday",
]
# Observed only: unavailable in the decoder window.
UNKNOWN_REALS = [
    "temp_max_f", "temp_min_f", "temp_mean_f", "precip_in", "snowfall_in",
    "wind_max_mph",
]


# Isolated so the ablation drops exactly these.
EVENT_CATEGORICALS = ["ev_football", "ev_move_in", "ev_commencement", "ev_any",
                      "is_fall_saturday"]


def build_datasets(daily: pd.DataFrame, cfg, use_events: bool = True):
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    known_categoricals = list(KNOWN_CATEGORICALS)
    if not use_events:
        # Same architecture and inputs, event schedule removed. Isolates the
        # covariate rather than comparing across model classes.
        known_categoricals = [c for c in known_categoricals
                              if c not in EVENT_CATEGORICALS]

    target = cfg["model"]["target"]
    enc, hor = cfg["model"]["encoder_days"], cfg["model"]["horizon_days"]
    n_train, n_val_end = chronological_split(
        daily, cfg["split"]["train_frac"], cfg["split"]["val_frac"]
    )

    df = daily.copy()
    df["series"] = "umpd"  # single time series; TFT still wants a group id
    for c in known_categoricals:
        df[c] = df[c].astype(str).astype("category")

    training = TimeSeriesDataSet(
        df.iloc[:n_train],
        time_idx="time_idx",
        target=target,
        group_ids=["series"],
        max_encoder_length=enc,
        max_prediction_length=hor,
        static_categoricals=["series"],
        time_varying_known_reals=KNOWN_REALS,
        time_varying_known_categoricals=known_categoricals,
        time_varying_unknown_reals=[target] + UNKNOWN_REALS,
        target_normalizer=GroupNormalizer(groups=["series"], transformation=None),
        categorical_encoders={c: NaNLabelEncoder(add_nan=True) for c in known_categoricals},
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=False,
        allow_missing_timesteps=False,
    )

    # Reuse the training schema (same encoders and normalizer) and carry the
    # encoder context preceding each split.
    validation = TimeSeriesDataSet.from_dataset(
        training, df.iloc[: n_val_end], predict=False, stop_randomization=True,
        min_prediction_idx=n_train,
    )
    test = TimeSeriesDataSet.from_dataset(
        training, df, predict=False, stop_randomization=True,
        min_prediction_idx=n_val_end,
    )
    return training, validation, test, (n_train, n_val_end)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-epochs", type=int, default=None,
                    help="override config, useful for a fast smoke run")
    ap.add_argument("--no-events", action="store_true",
                    help="ablation: drop the event calendar, keep everything else")
    ap.add_argument("--name", default=None, help="output name (default tft)")
    ap.add_argument("--seed", type=int, default=None,
                    help="override config.yaml's fixed seed, for multi-seed runs")
    args = ap.parse_args()
    use_events = not args.no_events
    name = args.name or ("tft" if use_events else "tft_no_events")

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seeds(seed)

    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint

    class LossHistory(Callback):
        """Collect per-epoch train/val loss for the loss-curve figure."""
        def __init__(self):
            self.rows = []

        def on_train_epoch_end(self, trainer, pl_module):
            # runs after this epoch's validation, so both metrics are final
            m = trainer.callback_metrics
            self.rows.append({
                "epoch": trainer.current_epoch,
                "train_loss": float(m["train_loss_epoch"]) if "train_loss_epoch" in m else None,
                "val_loss": float(m["val_loss"]) if "val_loss" in m else None,
            })
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss

    mcfg = cfg["model"]
    quantiles = mcfg["quantiles"]
    daily = load_daily(cfg)
    training, validation, test, (n_train, n_val_end) = build_datasets(
        daily, cfg, use_events=use_events
    )
    print(f"Run '{name}': event calendar {'INCLUDED' if use_events else 'ABLATED'}")

    bs = mcfg["batch_size"]
    train_loader = training.to_dataloader(train=True, batch_size=bs, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=bs * 2, num_workers=0)
    test_loader = test.to_dataloader(train=False, batch_size=bs * 2, num_workers=0)
    print(f"TFT: {len(training)} train / {len(validation)} val / {len(test)} test windows")

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=mcfg["learning_rate"],
        hidden_size=mcfg["hidden_size"],
        attention_head_size=mcfg["attention_head_size"],
        dropout=mcfg["dropout"],
        hidden_continuous_size=mcfg["hidden_continuous_size"],
        loss=QuantileLoss(quantiles=quantiles),
        optimizer="adam",
        log_interval=-1,
    )
    print(f"  {tft.size() / 1e3:.1f}k parameters")

    max_epochs = args.max_epochs or mcfg["max_epochs"]
    ckpt_dir = Path(cfg["paths"]["results_dir"]) / "checkpoints" / name
    # EarlyStopping stops but does not restore best weights; without this we
    # would predict with the final (overfit) epoch. Selection is on val_loss
    # only -- the test span never chooses an epoch.
    checkpoint = ModelCheckpoint(
        dirpath=str(ckpt_dir), filename="best", monitor="val_loss", mode="min",
        save_top_k=1, save_last=False,
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        gradient_clip_val=mcfg["gradient_clip_val"],
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=mcfg["patience"], mode="min"),
            checkpoint,
            (loss_history := LossHistory()),
        ],
        enable_progress_bar=True,
        enable_model_summary=False,
        logger=False,
        deterministic=False,
    )

    t0 = time.perf_counter()
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
    train_seconds = time.perf_counter() - t0
    last_epoch = trainer.current_epoch + 1

    if loss_history.rows:
        loss_path = Path(cfg["paths"]["results_dir"]) / f"{name}_loss_curve.csv"
        pd.DataFrame(loss_history.rows).to_csv(loss_path, index=False)
        print(f"  wrote {loss_path}")

    best_path = checkpoint.best_model_path
    if best_path:
        best_val = float(checkpoint.best_model_score)
        tft = TemporalFusionTransformer.load_from_checkpoint(best_path)
        print(f"  trained {last_epoch} epochs in {train_seconds:.1f}s; "
              f"restored best checkpoint (val_loss={best_val:.4f})")
    else:
        print(f"  trained {last_epoch} epochs in {train_seconds:.1f}s "
              f"(no checkpoint written; using final weights)")

    # --- predict the test span -------------------------------------------------
    t0 = time.perf_counter()
    raw = tft.predict(test_loader, mode="quantiles", return_x=True)
    infer_seconds = time.perf_counter() - t0

    preds = np.asarray(raw.output)            # (n_windows, horizon, n_quantiles)
    dec_time_idx = np.asarray(raw.x["decoder_time_idx"])
    actual_lookup = daily.set_index("time_idx")[mcfg["target"]].to_dict()
    date_lookup = daily.set_index("time_idx")["date"].dt.strftime("%Y-%m-%d").to_dict()

    rows = []
    for w in range(preds.shape[0]):
        idxs = dec_time_idx[w]
        origin_idx = int(idxs[0]) - 1
        for h in range(preds.shape[1]):
            ti = int(idxs[h])
            q = sorted(float(max(0.0, v)) for v in preds[w, h, :])
            rows.append([
                date_lookup[origin_idx], date_lookup[ti], h + 1,
                float(actual_lookup[ti]), q[0], q[1], q[2],
            ])

    out = Path(cfg["paths"]["predictions_dir"]) / f"{name}.csv"
    write_predictions(rows, str(out), mcfg["horizon_days"])
    print(f"  wrote {len(rows):,} forecasts -> {out.name}")

    pd.DataFrame([{
        "model": name, "train_seconds": round(train_seconds, 2),
        "inference_seconds": round(infer_seconds, 2),
        "epochs": last_epoch,
        "parameters": int(tft.size()),
    }]).to_csv(Path(cfg["paths"]["results_dir"]) / f"{name}_timings.csv", index=False)

    # Variable importances / attention, for the interpretability figure.
    try:
        interp_raw = tft.predict(test_loader, mode="raw", return_x=True)
        interp = tft.interpret_output(interp_raw.output, reduction="sum")
        _save_importances(tft, interp, cfg, name)
    except Exception as exc:  # interpretation is optional
        print(f"  [warn] could not extract interpretation: {exc}")

    # Copy the best checkpoint, not trainer.save_checkpoint(): the trainer
    # still holds the final-epoch weights, which are not what predicted above.
    ckpt = Path(cfg["paths"]["results_dir"]) / f"{name}_model.ckpt"
    if best_path:
        shutil.copyfile(best_path, ckpt)
    else:
        trainer.save_checkpoint(ckpt)
    print(f"  checkpoint -> {ckpt.name}")


def _save_importances(tft, interp, cfg, name):
    """Save variable importances and the attention curve."""
    import torch

    out_dir = Path(cfg["paths"]["results_dir"])
    frames = []
    for block in ("encoder_variables", "decoder_variables", "static_variables"):
        if block not in interp:
            continue
        weights = interp[block]
        weights = weights.detach().cpu().numpy() if torch.is_tensor(weights) else np.asarray(weights)
        names = getattr(tft, block.replace("_variables", "_variables"), None)
        names = {
            "encoder_variables": tft.encoder_variables,
            "decoder_variables": tft.decoder_variables,
            "static_variables": tft.static_variables,
        }[block]
        total = float(weights.sum()) or 1.0
        # Don't bind to `name`: it would shadow the run name used below.
        for var_name, w in zip(names, weights):
            frames.append({"block": block, "variable": var_name,
                           "importance": float(w) / total})
    if frames:
        pd.DataFrame(frames).sort_values(
            ["block", "importance"], ascending=[True, False]
        ).to_csv(out_dir / f"{name}_variable_importance.csv", index=False)
        print(f"  wrote {name}_variable_importance.csv")

    if "attention" in interp:
        att = interp["attention"]
        att = att.detach().cpu().numpy() if torch.is_tensor(att) else np.asarray(att)
        pd.DataFrame({
            "position": np.arange(-len(att) + 1, 1), "attention": att,
        }).to_csv(out_dir / f"{name}_attention.csv", index=False)
        print(f"  wrote {name}_attention.csv")


if __name__ == "__main__":
    main()