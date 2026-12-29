"""Final score for the finished LSTM. Run this ONCE, when all tuning is done:
    python lstm_model/evaluate.py --final

Part 1  Test set: fold 1, scored with the saved model.
Part 2  Rotation: same settings, each fold takes a turn as the test set, the same
        way XGBoost was scored. This trains 100 more networks and takes 5 to 10 minutes.

Do not change the model because of these results. That would turn the test set
into training data. While tuning, use the validation scores from train.py instead.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from evaluation.scoring import choose_threshold, reading_metrics, test_metrics  # noqa: E402
from lstm_model.model import predict_windows  # noqa: E402
from lstm_model.predict import load_model  # noqa: E402
from lstm_model.preprocessing import (METRICS_DIR, TARGETS, TEST_FOLD, TRAIN_FOLDS, load_rows,  # noqa: E402
                                      windows_for)
from lstm_model.train import fit_group, held_out_predictions  # noqa: E402

ALL_FOLDS = (TEST_FOLD, *TRAIN_FOLDS)


def predict_fold(rows, windows, config, fold) -> tuple[pd.DataFrame, dict]:
    """Predictions and alarm levels for one fold, using networks that never saw it."""
    check = (rows["fold"] == fold).to_numpy()
    if fold == TEST_FOLD:
        models, scaler = load_model()[1], config["scaler"]
        levels = {name: config[name]["threshold"] for name in ("warning", "critical")}
    else:
        folds = [f for f in ALL_FOLDS if f != fold]
        train = rows["fold"].isin(folds).to_numpy()
        train_rows = rows[train].reset_index(drop=True)
        held_out = held_out_predictions(train_rows, windows[train], config["settings"], folds,
                                        config["epochs"]).mean(axis=0)
        levels = {name: round(choose_threshold(train_rows[target], held_out[:, i]), 4)
                  for i, (name, target) in enumerate(zip(("warning", "critical"), TARGETS))}
        models, scaler = fit_group(windows[train], train_rows[TARGETS].to_numpy(), config["settings"], config["epochs"])
    result = rows[check].copy()
    probability = predict_windows(models, windows[check], scaler)
    for i, name in enumerate(("warning", "critical")):
        result[f"probability_{name}"] = probability[:, i]
    result["alarm_LSTM"] = result["probability_warning"] >= levels["warning"]
    result["alarm_critical"] = result["probability_critical"] >= levels["critical"]
    return result, levels


def score_all(rows: pd.DataFrame) -> dict:
    critical = rows.assign(ignition_within_180s=rows["ignition_within_60s"])
    return {
        "LSTM": {**reading_metrics(rows, rows["alarm_LSTM"], rows["probability_warning"]),
                 **test_metrics(rows, rows["alarm_LSTM"])},
        "LSTM critical level (60 s)": {
            **reading_metrics(critical, rows["alarm_critical"], rows["probability_critical"]),
            **test_metrics(rows, rows["alarm_critical"])},
    }


def main() -> None:
    rows, config = load_rows(), load_model()[0]
    windows = windows_for(rows, config["settings"]["window"])
    parts, levels = {}, {}
    for fold in ALL_FOLDS:
        parts[fold], levels[f"fold {fold}"] = predict_fold(rows, windows, config, fold)
        print(f"Fold {fold} done")
    rotation = pd.concat(parts.values(), ignore_index=True)

    results = {"test_set": score_all(parts[TEST_FOLD]), "rotation": score_all(rotation),
               "rotation_each_fold": {f"fold {f}": score_all(p)["LSTM"] for f, p in parts.items()},
               "alarm_levels": levels}
    (METRICS_DIR / "lstm_results.json").write_text(json.dumps(results, indent=2))
    rotation.round(5).to_csv(METRICS_DIR / "lstm_predictions.csv", index=False)
    for name in ("test_set", "rotation"):
        print(f"\n=== {name} ===")
        print(pd.DataFrame(results[name]).round(3).to_string())


if __name__ == "__main__":
    if "--final" not in sys.argv:
        sys.exit("This opens the test set, which should happen only once.\n"
                 "Still tuning? Use the validation scores from train.py.\n"
                 "Finished?     Run: python lstm_model/evaluate.py --final")
    main()
