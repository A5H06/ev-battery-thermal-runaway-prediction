"""Score the finished XGBoost model and compare it with simple alarms.

Run after train.py, from the project folder:
    python xgboost_model/evaluate.py

Part 1  Test set: fold 1, never used for training, tuning or choosing features.
Part 2  Rotation: same settings, each fold takes a turn as the test set. This gives
        every experiment one held-out prediction, so the result depends less on luck.
        Folds 2 to 5 helped choose the settings, so this part is slightly optimistic.

Do not change the model because of these results. That would turn the test set
into training data.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from evaluation.scoring import choose_threshold, reading_metrics, test_metrics  # noqa: E402
from xgboost_model.preprocessing import (CRITICAL_TARGET, METRICS_DIR, MODEL_DIR, TEST_FOLD,  # noqa: E402
                                         TRAIN_FOLDS, WARNING_TARGET, load_data)
from xgboost_model.train import held_out_predictions, make_model  # noqa: E402

ALL_FOLDS = (TEST_FOLD, *TRAIN_FOLDS)
XGB, TEMP, RULE = "XGBoost", "Temperature alarm", "Temperature and rate alarm"


def fit_rule(rows: pd.DataFrame, min_recall: float) -> tuple[float, float]:
    """Fewest false alarms for 'hot AND heating fast enough' at the same recall as XGBoost."""
    y = rows[WARNING_TARGET].to_numpy() == 1
    temp, rate = rows["surface_temp_c"].to_numpy(), rows["dT_dt_30s"].to_numpy()
    best = (np.inf, 0.0, 0.0)
    for t in range(120, 175):
        for r in np.arange(-0.20, 0.30, 0.01):
            alarm = (temp >= t) & (rate >= r)
            if alarm[y].mean() >= min_recall:
                best = min(best, (alarm[~y].mean(), float(t), round(float(r), 2)))
    return best[1], best[2]


def fit_and_predict(data: pd.DataFrame, config: dict, test_fold: int) -> tuple[pd.DataFrame, dict]:
    """Train on four folds, choose alarm levels there, then predict the fifth."""
    folds = [f for f in ALL_FOLDS if f != test_fold]
    fit = data[data["fold"].isin(folds)].reset_index(drop=True)
    check = data[data["fold"] == test_fold].reset_index(drop=True)
    features, settings = config["features"], config["settings"]
    levels = {}
    for name, target in (("warning", WARNING_TARGET), ("critical", CRITICAL_TARGET)):
        n_trees = config[name]["n_trees"]
        held_out = held_out_predictions(fit, features, target, settings, n_trees, folds)
        levels[name] = choose_threshold(fit[target], held_out)
        model = make_model(settings, features, n_trees).fit(fit[features], fit[target])
        check[f"probability_{name}"] = model.predict_proba(check[features])[:, 1]
        if name == "warning":
            recall = (held_out[fit[target] == 1] >= levels[name]).mean()

    levels["temperature"] = choose_threshold(fit[WARNING_TARGET], fit["surface_temp_c"])
    levels["rule_temperature"], levels["rule_rate"] = fit_rule(fit, recall)
    check["alarm_" + XGB] = check["probability_warning"] >= levels["warning"]
    check["alarm_critical"] = check["probability_critical"] >= levels["critical"]
    check["alarm_" + TEMP] = check["surface_temp_c"] >= levels["temperature"]
    check["alarm_" + RULE] = ((check["surface_temp_c"] >= levels["rule_temperature"])
                              & (check["dT_dt_30s"] >= levels["rule_rate"]))
    return check, {k: round(float(v), 4) for k, v in levels.items()}


def score_all(rows: pd.DataFrame) -> dict:
    scores = {XGB: rows["probability_warning"], TEMP: rows["surface_temp_c"], RULE: None}
    result = {name: {**reading_metrics(rows, rows["alarm_" + name], s), **test_metrics(rows, rows["alarm_" + name])}
              for name, s in scores.items()}
    critical = rows.assign(ignition_within_180s=rows[CRITICAL_TARGET])
    result["XGBoost critical level (60 s)"] = {
        **reading_metrics(critical, rows["alarm_critical"], rows["probability_critical"]),
        **test_metrics(rows, rows["alarm_critical"])}
    return result


def ranges(rows: pd.DataFrame, repeats: int = 300) -> dict:
    """95% ranges, found by redrawing whole experiments at random."""
    rng = np.random.default_rng(42)
    groups = [g for _, g in rows.groupby("experiment_id")]
    keep = ["recall", "precision", "false_alarm_rate", "roc_auc", "pr_auc", "roc_auc_140c_or_above"]
    draws = []
    for _ in range(repeats):
        sample = pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        m = reading_metrics(sample, sample["alarm_" + XGB], sample["probability_warning"])
        draws.append([m[k] for k in keep])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {k: [round(float(a), 3), round(float(b), 3)] for k, a, b in zip(keep, low, high)}


def main() -> None:
    data = load_data()
    config = json.loads((MODEL_DIR / "model_config.json").read_text())

    parts, levels = {}, {}
    for fold in ALL_FOLDS:
        parts[fold], levels[fold] = fit_and_predict(data, config, fold)
    test, rotation = parts[TEST_FOLD], pd.concat(parts.values(), ignore_index=True)

    # The saved model must give exactly the same alarms as the one scored here.
    assert abs(levels[TEST_FOLD]["warning"] - config["warning"]["threshold"]) < 1e-3

    results = {"test_set": score_all(test), "rotation": score_all(rotation),
               "rotation_95_percent_range": ranges(rotation),
               "rotation_each_fold": {f"fold {f}": score_all(p)[XGB] for f, p in parts.items()},
               "alarm_levels": {f"fold {f}": v for f, v in levels.items()}}
    (METRICS_DIR / "xgboost_results.json").write_text(json.dumps(results, indent=2))
    columns = ["experiment_id", "fold", "time_s", "surface_temp_c", "time_to_ignition_s", WARNING_TARGET,
               CRITICAL_TARGET, "probability_warning", "probability_critical"]
    columns += [c for c in rotation if c.startswith("alarm_")]
    rotation[columns].round(5).to_csv(METRICS_DIR / "xgboost_predictions.csv", index=False)

    for name in ("test_set", "rotation"):
        print(f"\n=== {name} ===")
        print(pd.DataFrame(results[name]).round(3).to_string())
    print("\n95% ranges (rotation):", results["rotation_95_percent_range"])
    print("\nROC-AUC per fold:", {k: round(v["roc_auc"], 3) for k, v in results["rotation_each_fold"].items()})
    print("Alarm levels:", results["alarm_levels"]["fold 1"])


if __name__ == "__main__":
    main()
