"""Save the feature dataset used to train XGBoost.

Run after build_nist_dataset.py and make_split.py, from the project folder:
    python data_preparation/build_features.py

It has the same readings and labels as nist_early_warning.csv, with all tested
features and the shared fold added.
"""
import pandas as pd

import build_nist_dataset as nist
from features import CELL_FEATURES, CORE_FEATURES, OTHER_FEATURES
from make_split import SPLIT_FILE

OUTPUT_FILE = nist.PROCESSED_DIR / "nist_features.csv"
INFO = ["experiment_id", "fold", "split", "time_s"]
LABELS = ["time_to_ignition_s", "ignition_within_180s", "risk_level"]


def build_features() -> pd.DataFrame:
    clean = pd.read_csv(nist.CLEANED_DIR / "nist_timeseries_clean.csv")
    labels = pd.read_csv(nist.PROCESSED_DIR / "nist_early_warning.csv")
    split = pd.read_csv(SPLIT_FILE)

    # Compute on full histories first, then keep only the labelled readings.
    data = nist.add_features(clean[clean["before_event"]])
    data = data.merge(labels[["experiment_id", "time_s"] + LABELS], on=["experiment_id", "time_s"])
    data = data.merge(split[["experiment_id", "fold", "split"]], on="experiment_id")
    return data[INFO + CORE_FEATURES + CELL_FEATURES + OTHER_FEATURES + LABELS]


if __name__ == "__main__":
    features = build_features()
    features.round(5).to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(features):,} readings and "
          f"{len(CORE_FEATURES + CELL_FEATURES + OTHER_FEATURES)} features to {OUTPUT_FILE.name}")
    print("Core features:", ", ".join(CORE_FEATURES))
