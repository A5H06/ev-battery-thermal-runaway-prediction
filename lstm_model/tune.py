"""Search for good LSTM settings using folds 2 to 5 only. Takes 30 to 40 minutes.

Run from the project folder:
    python lstm_model/tune.py

Round 1  24 random settings, the same number as for XGBoost, one run each.
Round 2  the best 5 again with two more random seeds. Luck alone moves the score by
         about 0.005, so one run is not enough to pick a winner.

The winner has the lowest average log loss over its three runs. It is already in
SETTINGS in train.py, so run this again only if you change the search.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from lstm_model.preprocessing import METRICS_DIR, load_training_rows, windows_for  # noqa: E402
from lstm_model.train import SEED, WORKERS, best_epochs, early_stopping_history  # noqa: E402

SEARCH_SPACE = {
    "window": [41, 60, 90, 120],              # seconds of history the LSTM reads
    "hidden": [16, 32, 64],                   # size of the LSTM's memory
    "layers": [1, 2],
    "dropout": [0.0, 0.2, 0.4],               # share of the memory hidden at random
    "learning_rate": [0.001, 0.003, 0.01],    # how big each learning step is
    "weight_decay": [0.0, 0.0001],            # penalty on large weights
    "batch_size": [256],
}
N_SETTINGS = 24
N_FINALISTS = 5
SEEDS = (SEED, 1, 2)
OUTPUT = METRICS_DIR / "lstm_tuning.csv"


@lru_cache(maxsize=1)
def training_rows() -> pd.DataFrame:
    return load_training_rows()


def score(settings: dict, seed: int) -> dict:
    """Average validation log loss over the four folds."""
    rows, start = training_rows(), time.time()
    best = best_epochs(early_stopping_history(rows, windows_for(rows, settings["window"]), settings, seed, workers=1))
    return {**settings, "seed": seed, "log_loss": best["validation_loss"].mean(),
            "epochs": int(best["epoch"].median()), "seconds": round(time.time() - start)}


def run_all(pool, jobs: list[tuple[dict, int]]) -> pd.DataFrame:
    results = []
    for done in as_completed([pool.submit(score, *job) for job in jobs]):
        results.append(done.result())
        r = results[-1]
        print(f"  {len(results):>2} of {len(jobs)}: log loss {r['log_loss']:.4f}  window {r['window']}, "
              f"hidden {r['hidden']}, layers {r['layers']}, dropout {r['dropout']}, rate {r['learning_rate']}, "
              f"decay {r['weight_decay']}, seed {r['seed']} ({r['seconds']} s)", flush=True)
    return pd.DataFrame(results)


def main() -> None:
    names = list(SEARCH_SPACE)
    candidates = list(ParameterSampler(SEARCH_SPACE, N_SETTINGS, random_state=SEED))
    with ProcessPoolExecutor(WORKERS) as pool:
        print(f"Round 1: {N_SETTINGS} settings, {WORKERS} at a time")
        runs = run_all(pool, [(c, SEED) for c in candidates])
        finalists = runs.nsmallest(N_FINALISTS, "log_loss")[names].to_dict("records")
        print(f"\nRound 2: best {N_FINALISTS} with two more seeds")
        runs = pd.concat([runs, run_all(pool, [(f, s) for f in finalists for s in SEEDS[1:]])])

    table = runs.groupby(names, as_index=False).agg(
        runs=("seed", "size"), log_loss=("log_loss", "mean"), lowest=("log_loss", "min"),
        highest=("log_loss", "max"), epochs=("epochs", "median"))
    # Finalists first, because their averages are the reliable ones.
    table = table.sort_values(["runs", "log_loss"], ascending=[False, True]).reset_index(drop=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(OUTPUT, index=False)
    print("\n" + table.round(4).to_string())
    print("\nWinner:", table[names].to_dict("records")[0])


if __name__ == "__main__":
    main()
