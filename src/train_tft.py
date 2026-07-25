"""
Stage 5: Temporal Fusion Transformer for daily incident volume.

Adapted from the Temporal Fusion Transformer of Lim et al. (2021) via the
open-source `pytorch-forecasting` implementation, as declared in the proposal.
What we adapt rather than inherit:

  * Covariate design. The TFT's defining property is that it separates inputs
    that are known in advance from inputs that are only observed. We exploit
    that directly: the campus event calendar (home football games) is declared
    `time_varying_known_categoricals`, so at prediction time the decoder can
    attend to a game seven days out. Weather and the incident history are
    `time_varying_unknown_*`, since neither is knowable in advance. This split
    is the mechanism behind the whole novelty claim, and it is the part a
    history-only model structurally cannot express.
  * A single series with an explicit COVID regime. The 2020 level shift
    (5.13 -> 2.55 incidents/day) is passed as a static-free time-varying known
    feature plus a recovery ramp, rather than being left for the model to
    absorb as noise.
  * Quantile output at [0.1, 0.5, 0.9] via QuantileLoss, matching the
    proposal's requirement of a predicted range rather than a point estimate.

Reference:
  Lim, B., Arik, S. O., Loeff, N., & Pfister, T. (2021). Temporal Fusion
  Transformers for interpretable multi-horizon time series forecasting.
  International Journal of Forecasting, 37(4), 1748-1764.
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
from splits import chronological_split, load_daily, write_predictions

warnings.filterwarnings("ignore")

# Known in advance: calendar structure and the event schedule. These are the
# covariates a dispatcher genuinely has in hand a week out.
KNOWN_REALS = [
    "time_idx", "day_of_year", "week_of_year", "covid_recovery",
]
KNOWN_CATEGORICALS = [
    "day_of_week", "month", "is_weekend", "is_fall_term", "is_spring_term",
    "is_summer_session", "is_in_semester", "is_break", "is_covid",
    "ev_football", "ev_move_in", "ev_commencement", "ev_any", "is_fall_saturday",
]
# Observed only: cannot be used for the future decoder window.
UNKNOWN_REALS = [
    "temp_max_f", "temp_min_f", "temp_mean_f", "precip_in", "snowfall_in",
    "wind_max_mph",
]


# The event columns, isolated so the ablation can drop exactly these and
# nothing else.
EVENT_CATEGORICALS = ["ev_football", "ev_move_in", "ev_commencement", "ev_any",
                      "is_fall_saturday"]


def build_datasets(daily: pd.DataFrame, cfg, use_events: bool = True):
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    known_categoricals = list(KNOWN_CATEGORICALS)
    if not use_events:
        # Ablation: identical architecture, identical calendar and weather
        # inputs, but the event schedule removed. This isolates the
        # contribution of the covariate the novelty claim rests on, rather
        # than comparing the TFT against a different model class.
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
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=False,
        allow_missing_timesteps=False,
    )

    # Validation and test reuse the training schema exactly (same encoders and
    # normalizer), and include the encoder context that precedes each split so
    # the first forecastable day is not lost.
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
    args = ap.parse_args()
    use_events = not args.no_events
    name = args.name or ("tft" if use_events else "tft_no_events")

    cfg = load_config(args.config)
    set_seeds(cfg["seed"])

    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import EarlyStopping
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
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        gradient_clip_val=mcfg["gradient_clip_val"],
        callbacks=[EarlyStopping(monitor="val_loss", patience=mcfg["patience"],
                                mode="min")],
        enable_progress_bar=True,
        enable_model_summary=False,
        logger=False,
        deterministic=False,
    )

    t0 = time.perf_counter()
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
    train_seconds = time.perf_counter() - t0
    print(f"  trained in {train_seconds:.1f}s over {trainer.current_epoch + 1} epochs")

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
        "epochs": trainer.current_epoch + 1,
        "parameters": int(tft.size()),
    }]).to_csv(Path(cfg["paths"]["results_dir"]) / f"{name}_timings.csv", index=False)

    # Variable importances / attention, for the interpretability figure.
    try:
        interp_raw = tft.predict(test_loader, mode="raw", return_x=True)
        interp = tft.interpret_output(interp_raw.output, reduction="sum")
        _save_importances(tft, interp, cfg, name)
    except Exception as exc:  # interpretation is a nice-to-have, not the deliverable
        print(f"  [warn] could not extract interpretation: {exc}")

    ckpt = Path(cfg["paths"]["results_dir"]) / f"{name}_model.ckpt"
    trainer.save_checkpoint(ckpt)
    print(f"  checkpoint -> {ckpt.name}")


def _save_importances(tft, interp, cfg, name):
    """Persist encoder/decoder variable importances and the attention curve."""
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
        # NB: do not bind the loop variable to `name` -- it would shadow the
        # run name used for the output filenames below.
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
