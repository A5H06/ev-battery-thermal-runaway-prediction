"""Assign each NIST experiment to one of five folds, shared by XGBoost and the LSTM.

Run once, after build_nist_dataset.py, from the project folder:
    python data_preparation/make_split.py

Fold 1 is the test set. Folds 2 to 5 are for training and tuning: train on three,
validate on the fourth, and rotate. Whole experiments are assigned, never readings.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "datasets/cleaned/nist_experiments.csv"
SPLIT_FILE = ROOT / "datasets/processed/nist_split.csv"
N_FOLDS = 5
TEST_FOLD = 1
SEED = 42


def make_split(experiments: pd.DataFrame) -> pd.DataFrame:
    """Sort similar experiments together, then deal them out like cards."""
    exps = experiments[experiments["usable"]].copy()
    exps["ignited"] = exps["paper_outcome"] != "no_ignition"
    # Shuffle first so that the order among identical experiments is random.
    exps = exps.sample(frac=1, random_state=SEED)
    exps = exps.sort_values(["ignited", "cell_type", "soc_percent", "paper_outcome"], kind="stable")
    exps["fold"] = [i % N_FOLDS + 1 for i in range(len(exps))]
    exps["split"] = exps["fold"].map(lambda f: "test" if f == TEST_FOLD else "train")
    cols = ["experiment_id", "fold", "split", "cell_type", "soc_percent", "paper_outcome", "ignited"]
    return exps[cols].sort_values("experiment_id").reset_index(drop=True)


if __name__ == "__main__":
    split = make_split(pd.read_csv(EXPERIMENTS))
    split.to_csv(SPLIT_FILE, index=False)
    print("Experiments per fold (fold 1 = test):")
    summary = split.groupby("fold").agg(
        experiments=("experiment_id", "size"), ignited=("ignited", "sum"),
        cells_18650=("cell_type", lambda s: (s == 18650).sum()), mean_soc=("soc_percent", "mean"))
    summary.insert(2, "not_ignited", summary["experiments"] - summary["ignited"])
    print(summary.round(1).to_string())
