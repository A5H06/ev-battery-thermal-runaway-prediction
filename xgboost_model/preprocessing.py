"""Data loading and paths for the XGBoost model.

XGBoost does not need scaled inputs, so there is no scaler to fit or save.
"""
from pathlib import Path

import pandas as pd

from data_preparation.features import CELL_FEATURES, CORE_FEATURES, MIN_READINGS, compute_features  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "datasets/processed/nist_features.csv"
MODEL_DIR = ROOT / "xgboost_model/saved_model"
METRICS_DIR = ROOT / "evaluation/metrics"
FIGURES_DIR = ROOT / "documentation/figures"

TRAIN_FOLDS = (2, 3, 4, 5)
TEST_FOLD = 1
WARNING_TARGET = "ignition_within_180s"
CRITICAL_TARGET = "ignition_within_60s"
FEATURE_SETS = {"core": CORE_FEATURES, "core_and_cell": CORE_FEATURES + CELL_FEATURES}


def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_FILE)
    data[CRITICAL_TARGET] = (data["time_to_ignition_s"] <= 60).astype(int)
    return data


def load_training_data() -> pd.DataFrame:
    """Folds 2 to 5 only. Nothing in train.py may see the test fold."""
    data = load_data()
    return data[data["fold"].isin(TRAIN_FOLDS)].reset_index(drop=True)
