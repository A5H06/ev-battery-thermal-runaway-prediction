"""Train and save the LSTM using folds 2 to 5 only.

Run from the project folder (two to five minutes):
    python lstm_model/train.py

Step 1  Early stopping on each validation fold finds how many epochs to train for.
Step 2  Each fold is predicted by networks that never saw it. This sets the alarm levels.
Step 3  Five networks learn from all four training folds and are saved.

Why five? One LSTM changes noticeably with its random starting point. Averaging five
gives steadier probabilities.
"""
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from evaluation.scoring import HOLD_S, choose_threshold, reading_metrics, test_metrics  # noqa: E402
from lstm_model.model import ThermalLSTM, predict_windows  # noqa: E402
from lstm_model.network import save_networks  # noqa: E402
from lstm_model.preprocessing import (METRICS_DIR, MIN_READINGS, MODEL_DIR, TARGETS, TRAIN_FOLDS,  # noqa: E402
                                      fit_scaler, load_training_rows, scale, to_channels, windows_for)

# The winner of tune.py. See evaluation/metrics/lstm_tuning.csv for everything that was tried.
SETTINGS = {
    "window": 60,             # seconds of history the LSTM reads
    "hidden": 16,             # size of the LSTM's memory
    "layers": 1,
    "dropout": 0.2,           # share of the memory hidden at random, against overfitting
    "learning_rate": 0.003,   # how big each learning step is
    "weight_decay": 0.0,      # penalty on large weights, against overfitting
    "batch_size": 256,        # windows looked at before each learning step
}

MAX_EPOCHS = 40               # one epoch = one pass through the training windows
PATIENCE = 6                  # early stopping: give up after this many epochs without improvement
TRAIN_EVERY = 3               # learn from every 3rd window, because neighbours are nearly identical
SEED = 42
N_NETWORKS = 5                # networks averaged in the final model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)      # a small network gains nothing from more, and results repeat exactly
WORKERS = 1 if DEVICE == "cuda" else max(1, min(6, (os.cpu_count() or 2) // 2 - 1))    # trainings at the same time


def fit(windows, targets, settings, epochs, seed, check=None):
    """Train one network. Returns the network, its scaler and the loss after each epoch.

    With `check` = (windows, targets), training stops early and the best epoch is kept.
    Without it, training runs for exactly `epochs`.
    """
    torch.manual_seed(seed)
    windows, targets = windows[::TRAIN_EVERY], targets[::TRAIN_EVERY]
    scaler = fit_scaler(windows)                     # from these training windows only
    x = torch.from_numpy(scale(windows, scaler)).to(DEVICE)
    y = torch.from_numpy(targets.astype(np.float32)).to(DEVICE)
    model = ThermalLSTM(settings["hidden"], settings["layers"], settings["dropout"]).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    loss_function = nn.BCEWithLogitsLoss()

    history, best = [], (np.inf, 0, None)            # best = (loss, epoch, weights)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x)).split(settings["batch_size"]):
            optimiser.zero_grad()
            loss = loss_function(model(x[batch]), y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # keeps LSTM training stable
            optimiser.step()
            total += loss.item() * len(batch)
        if check is None:
            continue
        probability = predict_windows([model], check[0], scaler)
        check_loss = log_loss(check[1][:, 0], probability[:, 0], labels=[0, 1])
        history.append({"epoch": epoch, "training_loss": total / len(x), "validation_loss": check_loss})
        if check_loss < best[0]:
            best = (check_loss, epoch, copy.deepcopy(model.state_dict()))
        elif epoch - best[1] >= PATIENCE:
            break
    if check is not None:
        model.load_state_dict(best[2])
    return model.cpu(), scaler, pd.DataFrame(history)


def fit_many(jobs: list[tuple], workers: int) -> list[tuple]:
    """Run fit() for each job, several at a time. The results are in the same order."""
    if workers == 1:
        return [fit(*job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fit, *zip(*jobs)))


def fit_group(windows, targets, settings, epochs, workers=WORKERS):
    """Train the networks that make up one model. They differ only in their random start."""
    fitted = fit_many([(windows, targets, settings, epochs, SEED + i) for i in range(N_NETWORKS)], workers)
    return [model for model, _, _ in fitted], fitted[0][1]


def early_stopping_history(rows, windows, settings, seed=SEED, workers=WORKERS) -> pd.DataFrame:
    """Train on three folds, stop when the fourth stops improving, and rotate."""
    targets, jobs = rows[TARGETS].to_numpy(), []
    for fold in TRAIN_FOLDS:
        check = (rows["fold"] == fold).to_numpy()
        jobs.append((windows[~check], targets[~check], settings, MAX_EPOCHS, seed, (windows[check], targets[check])))
    fitted = fit_many(jobs, workers)
    return pd.concat([h.assign(fold=f) for f, (_, _, h) in zip(TRAIN_FOLDS, fitted)], ignore_index=True)


def best_epochs(history: pd.DataFrame) -> pd.DataFrame:
    """The epoch with the lowest validation loss, for each fold."""
    return history.loc[history.groupby("fold")["validation_loss"].idxmin()]


def held_out_predictions(rows, windows, settings, folds, epochs, workers=WORKERS) -> np.ndarray:
    """Predict each fold with networks trained on the other listed folds.

    Shape: (network, row, target). Average over the first axis to get the model's answer.
    """
    targets, fold_of = rows[TARGETS].to_numpy(), rows["fold"].to_numpy()
    plan = [(fold, i) for fold in folds for i in range(N_NETWORKS)]
    jobs = []
    for fold, i in plan:
        train = np.isin(fold_of, folds) & (fold_of != fold)
        jobs.append((windows[train], targets[train], settings, epochs, SEED + i))
    predictions = np.full((N_NETWORKS, len(rows), 2), np.nan)
    for (fold, i), (model, scaler, _) in zip(plan, fit_many(jobs, workers)):
        predictions[i, fold_of == fold] = predict_windows([model], windows[fold_of == fold], scaler)
    return predictions


def main() -> None:
    rows, settings = load_training_rows(), SETTINGS
    windows = windows_for(rows, settings["window"])
    print(f"{rows['experiment_id'].nunique()} training experiments, {len(rows):,} readings, using {DEVICE}")

    history = early_stopping_history(rows, windows, settings)
    epochs = int(best_epochs(history)["epoch"].median())
    print("Best epoch on each validation fold:", best_epochs(history)["epoch"].tolist(), "- using", epochs)

    # Alarm levels are chosen on held-out predictions, the same way as for XGBoost.
    networks = held_out_predictions(rows, windows, settings, TRAIN_FOLDS, epochs)
    held_out = networks.mean(axis=0)
    thresholds = [choose_threshold(rows[t], held_out[:, i]) for i, t in enumerate(TARGETS)]
    alarm = held_out[:, 0] >= thresholds[0]
    losses = {"each_network": [round(log_loss(rows[TARGETS[0]], n[:, 0]), 4) for n in networks],
              "average_of_all": round(log_loss(rows[TARGETS[0]], held_out[:, 0]), 4)}
    print("\nValidation log loss:", losses)
    for name, value in {**reading_metrics(rows, alarm, held_out[:, 0]), **test_metrics(rows, alarm)}.items():
        print(f"  {name:<32}{value:.3f}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    history.round(5).to_csv(METRICS_DIR / "lstm_training_history.csv", index=False)
    validation = rows.assign(probability_warning=held_out[:, 0], probability_critical=held_out[:, 1])
    validation.round(5).to_csv(METRICS_DIR / "lstm_validation_predictions.csv", index=False)

    # The final networks learn from all four training folds.
    models, scaler = fit_group(windows, rows[TARGETS].to_numpy(), settings, epochs)
    channels = to_channels(windows)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weights = [model.state_dict() for model in models]
    torch.save(weights, MODEL_DIR / "lstm_model.pt")
    save_networks(weights, MODEL_DIR / "lstm_weights.npz")      # the same numbers, for predict.py
    config = {
        "settings": settings, "epochs": epochs, "networks": N_NETWORKS, "scaler": scaler,
        "min_readings": MIN_READINGS, "hold_seconds": HOLD_S,
        "warning": {"target": TARGETS[0], "threshold": round(thresholds[0], 4)},
        "critical": {"target": TARGETS[1], "threshold": round(thresholds[1], 4)},
        "validation_log_loss": losses,
        "trained_on_folds": list(TRAIN_FOLDS),
        "trained_on_experiments": sorted(rows["experiment_id"].unique().tolist()),
        "trained_range": {"low": channels.min(axis=(0, 1)).tolist(), "high": channels.max(axis=(0, 1)).tolist()},
    }
    (MODEL_DIR / "model_config.json").write_text(json.dumps(config, indent=2))
    print("\nSaved the model and its settings to", MODEL_DIR)


if __name__ == "__main__":
    main()
