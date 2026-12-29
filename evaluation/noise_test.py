"""How do both models cope with a less steady sensor? (one to two minutes)

Run from the project folder:
    python evaluation/noise_test.py

The NIST readings are very smooth. This adds SIMULATED random noise to the validation
experiments (folds 2 to 5) and gives exactly the same noisy readings to both models.
Every cell is predicted by models that were trained on clean readings from other cells.
The test set is not used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.scoring import reading_metrics  # noqa: E402
from lstm_model import predict as lstm_predict  # noqa: E402
from lstm_model import preprocessing as lstm_data  # noqa: E402
from lstm_model import train as lstm_train  # noqa: E402
from xgboost_model import predict as xgb_predict  # noqa: E402
from xgboost_model import preprocessing as xgb_data  # noqa: E402
from xgboost_model import train as xgb_train  # noqa: E402

NOISE_LEVELS = (0.0, 0.1, 0.25, 0.5, 1.0)     # typical size of the error, in °C
REPEATS = 3                                   # different random noise each time
OUTPUT = ROOT / "evaluation/comparison"
KEYS = ["experiment_id", "time_s"]


def train_fold_models(xgb_rows, lstm_rows) -> dict:
    """For each validation fold, both models trained on the other three folds."""
    xgb_config, lstm_config = xgb_predict.load_models()[0], lstm_predict.load_model()[0]
    features, trees = xgb_config["features"], xgb_config["warning"]["n_trees"]
    windows = lstm_data.windows_for(lstm_rows, lstm_config["settings"]["window"])
    targets = lstm_rows[lstm_data.TARGETS].to_numpy()
    models = {}
    for fold in xgb_data.TRAIN_FOLDS:
        fit = xgb_rows[xgb_rows["fold"] != fold]
        xgb = xgb_train.make_model(xgb_config["settings"], features, trees).fit(fit[features], fit[xgb_data.WARNING_TARGET])
        others = (lstm_rows["fold"] != fold).to_numpy()
        lstm = lstm_train.fit_group(windows[others], targets[others], lstm_config["settings"], lstm_config["epochs"])
        models[fold] = (xgb, lstm)
    return models


def alarms_with_noise(rows, readings, models, noise, rng) -> tuple[np.ndarray, np.ndarray]:
    """Alarms from both models on the same noisy readings."""
    xgb_config, lstm_config = xgb_predict.load_models()[0], lstm_predict.load_model()[0]
    xgb_p, lstm_p = np.empty(len(rows)), np.empty(len(rows))
    seconds, folds = rows["time_s"].to_numpy(), rows["fold"].to_numpy()
    for exp_id, positions in rows.groupby("experiment_id").indices.items():
        temperatures = readings[exp_id] + rng.normal(0, noise, len(readings[exp_id]))
        xgb, (networks, scaler) = models[folds[positions[0]]]
        features = xgb_data.compute_features(temperatures)[xgb_config["features"]].iloc[seconds[positions]]
        xgb_p[positions] = xgb.predict_proba(features)[:, 1]
        windows = lstm_data.make_windows(temperatures, lstm_config["settings"]["window"])[seconds[positions]]
        lstm_p[positions] = lstm_train.predict_windows(networks, windows, scaler)[:, 0]
    return xgb_p >= xgb_config["warning"]["threshold"], lstm_p >= lstm_config["warning"]["threshold"]


def main() -> None:
    xgb_rows = xgb_data.load_training_data().sort_values(KEYS).reset_index(drop=True)
    lstm_rows = lstm_data.load_training_rows().sort_values(KEYS).reset_index(drop=True)
    assert xgb_rows[KEYS].equals(lstm_rows[KEYS])
    readings = pd.read_csv(lstm_data.READINGS_FILE).sort_values(KEYS)
    readings = {e: g["surface_temp_c"].to_numpy() for e, g in readings.groupby("experiment_id")}
    models = train_fold_models(xgb_rows, lstm_rows)

    rng, table, false_alarms = np.random.default_rng(0), [], {}
    danger = (xgb_rows[xgb_data.WARNING_TARGET] == 1).to_numpy()
    for noise in NOISE_LEVELS:
        for repeat in range(REPEATS if noise else 1):
            for name, alarm in zip(("XGBoost", "LSTM"), alarms_with_noise(xgb_rows, readings, models, noise, rng)):
                m = reading_metrics(xgb_rows, alarm)
                table.append({"noise_c": noise, "repeat": repeat, "model": name,
                              **{k: m[k] for k in ("recall", "precision", "false_alarm_rate")}})
                count = pd.Series(alarm & ~danger).groupby(xgb_rows["experiment_id"]).sum()
                false_alarms.setdefault((name, noise), []).append(count)
    table = pd.DataFrame(table)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(OUTPUT / "noise_test.csv", index=False)
    print(table.groupby(["noise_c", "model"])[["recall", "precision", "false_alarm_rate"]].mean().round(3).to_string())

    # Is the extra harm from 0.5 °C of noise really different, or luck? Redraw whole experiments.
    safe = pd.Series(~danger).groupby(xgb_rows["experiment_id"]).sum().to_numpy()
    added = {n: (np.mean(false_alarms[n, 0.5], axis=0) - false_alarms[n, 0.0][0].to_numpy()) for n in ("XGBoost", "LSTM")}
    picks = rng.integers(len(safe), size=(5000, len(safe)))
    draws = {n: a[picks].sum(axis=1) / safe[picks].sum(axis=1) for n, a in added.items()}
    draws["LSTM minus XGBoost"] = draws["LSTM"] - draws["XGBoost"]
    summary = {n: [round(float(v), 4) for v in np.percentile(d, [2.5, 50, 97.5])] for n, d in draws.items()}
    (OUTPUT / "noise_summary.json").write_text(json.dumps({"added_false_alarm_rate_at_0.5c": summary}, indent=2))
    print("\nAdded false alarm rate at 0.5 °C (low, middle, high):", summary)


if __name__ == "__main__":
    main()
