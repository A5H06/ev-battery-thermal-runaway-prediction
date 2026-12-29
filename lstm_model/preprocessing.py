"""Data for the LSTM: load the readings, cut them into windows and scale them.

Nothing here comes from xgboost_model/, so the two models stay independent.
They share only the dataset, the folds, the labels and evaluation/scoring.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROWS_FILE = ROOT / "datasets/processed/nist_features.csv"             # which readings to score, labels, folds
READINGS_FILE = ROOT / "datasets/cleaned/nist_timeseries_clean.csv"   # every temperature, second by second
MODEL_DIR = ROOT / "lstm_model/saved_model"
METRICS_DIR = ROOT / "evaluation/metrics"

TRAIN_FOLDS = (2, 3, 4, 5)
TEST_FOLD = 1
TARGETS = ["ignition_within_180s", "ignition_within_60s"]
MIN_READINGS = 41          # XGBoost needs 41 readings before it can predict, so the LSTM waits too


def load_rows() -> pd.DataFrame:
    """One row per reading to predict. These are exactly the rows XGBoost is scored on."""
    rows = pd.read_csv(ROWS_FILE, usecols=["experiment_id", "fold", "time_s", "surface_temp_c",
                                           "time_to_ignition_s", "ignition_within_180s"])
    rows["ignition_within_60s"] = (rows["time_to_ignition_s"] <= 60).astype(int)
    return rows


def load_training_rows() -> pd.DataFrame:
    """Folds 2 to 5 only. Nothing in train.py may see the test fold."""
    rows = load_rows()
    return rows[rows["fold"].isin(TRAIN_FOLDS)].reset_index(drop=True)


def make_windows(temperatures, window: int) -> np.ndarray:
    """Sliding windows. Row t holds the last `window` readings, ending at second t.

    Example with window = 3:   readings 20 21 22 23   gives   20 20 20
                                                              20 20 21
                                                              20 21 22
                                                              21 22 23
    The start is padded with the first reading. No window ever contains a later reading.
    """
    temperatures = np.asarray(temperatures, dtype=np.float32)
    padded = np.concatenate([np.full(window - 1, temperatures[0], dtype=np.float32), temperatures])
    return np.lib.stride_tricks.sliding_window_view(padded, window)


def windows_for(rows: pd.DataFrame, window: int) -> np.ndarray:
    """The window that belongs to each row. The labels are already in `rows`."""
    readings = pd.read_csv(READINGS_FILE, usecols=["experiment_id", "time_s", "surface_temp_c"])
    result = np.empty((len(rows), window), dtype=np.float32)
    for exp_id, positions in rows.groupby("experiment_id").indices.items():
        temperatures = readings.loc[readings["experiment_id"] == exp_id].sort_values("time_s")["surface_temp_c"]
        result[positions] = make_windows(temperatures, window)[rows["time_s"].to_numpy()[positions]]
    return result


def to_channels(windows: np.ndarray) -> np.ndarray:
    """Two views of each window: how hot the cell is, and how it got there.

    Channel 0  temperature in °C
    Channel 1  temperature compared with the latest reading (shows heating or cooling)
    """
    return np.stack([windows, windows - windows[:, -1:]], axis=-1)


def fit_scaler(windows: np.ndarray) -> dict:
    """Mean and spread of each channel. Only ever call this on training windows."""
    channels = to_channels(windows)
    return {"mean": channels.mean(axis=(0, 1), dtype=np.float64).tolist(),
            "std": channels.std(axis=(0, 1), dtype=np.float64).tolist()}


def scale(windows: np.ndarray, scaler: dict) -> np.ndarray:
    """Put both channels on a similar scale, which helps a neural network learn."""
    return ((to_channels(windows) - scaler["mean"]) / scaler["std"]).astype(np.float32)
