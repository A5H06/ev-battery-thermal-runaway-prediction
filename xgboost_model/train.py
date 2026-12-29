"""Tune, train and save the XGBoost models using folds 2 to 5 only.

Run from the project folder (about a minute):
    python xgboost_model/train.py

Two models share the same features and settings:
    warning model   chance of ignition within 180 s (gives the risk score)
    critical model  chance of ignition within 60 s
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from evaluation.scoring import HOLD_S, choose_threshold  # noqa: E402
from xgboost_model.preprocessing import (CRITICAL_TARGET, FEATURE_SETS, METRICS_DIR, MIN_READINGS,  # noqa: E402
                                         MODEL_DIR, TRAIN_FOLDS, WARNING_TARGET, load_training_data)

SEED = 42
MAX_TREES = 500
N_SETTINGS = 24
SEARCH_SPACE = {
    "max_depth": [2, 3, 4],                # how complex each tree may be
    "learning_rate": [0.03, 0.05, 0.1],    # how much each tree adds
    "min_child_weight": [10, 50, 200],     # stops trees reacting to a few readings
    "subsample": [0.5, 0.7, 0.9],          # share of readings each tree sees
    "colsample_bytree": [0.75, 1.0],       # share of features each tree sees
    "reg_lambda": [1, 10],                 # penalty on large predictions
    "monotone": [False, True],             # True: hotter or faster never lowers the risk
}


def make_model(settings: dict, features: list[str], n_trees: int) -> XGBClassifier:
    params = {k: v for k, v in settings.items() if k != "monotone"}
    if settings["monotone"]:
        # Applies to temperature and heating rates only, not to cell details.
        params["monotone_constraints"] = {f: 1 for f in features if f.startswith(("surface", "dT"))}
    return XGBClassifier(n_estimators=n_trees, eval_metric="logloss", random_state=SEED, n_jobs=4, **params)


def loss_curves(data, features, target, settings) -> np.ndarray:
    """Validation loss after each tree, one row per validation fold."""
    curves = []
    for fold in TRAIN_FOLDS:
        fit, check = data[data["fold"] != fold], data[data["fold"] == fold]
        model = make_model(settings, features, MAX_TREES)
        model.fit(fit[features], fit[target], eval_set=[(check[features], check[target])], verbose=False)
        curves.append(model.evals_result()["validation_0"]["logloss"])
    return np.array(curves)


def tune(data) -> pd.DataFrame:
    """Try each setting on both feature sets. Lower validation loss is better."""
    candidates = list(ParameterSampler(SEARCH_SPACE, N_SETTINGS, random_state=SEED))
    jobs = [(name, s) for name in FEATURE_SETS for s in candidates]

    def run(job):
        name, settings = job
        average = loss_curves(data, FEATURE_SETS[name], WARNING_TARGET, settings).mean(axis=0)
        return {"feature_set": name, **settings, "n_trees": int(average.argmin()) + 1, "log_loss": average.min()}

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, jobs))
    return pd.DataFrame(results).sort_values("log_loss").reset_index(drop=True)


def held_out_predictions(data, features, target, settings, n_trees, folds) -> np.ndarray:
    """Predict each fold with a model trained on the other listed folds."""
    predictions = np.full(len(data), np.nan)
    for fold in folds:
        fit = data["fold"].isin(folds) & (data["fold"] != fold)
        check = data["fold"] == fold
        model = make_model(settings, features, n_trees).fit(data.loc[fit, features], data.loc[fit, target])
        predictions[check] = model.predict_proba(data.loc[check, features])[:, 1]
    return predictions


def main() -> None:
    data = load_training_data()
    tuning = tune(data)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    tuning.round(5).to_csv(METRICS_DIR / "xgboost_tuning.csv", index=False)
    print("Best settings for each feature set:")
    print(tuning.groupby("feature_set").head(3).round(4).to_string(index=False))

    # Cell details lower the loss slightly, but on the validation folds the alarm then
    # cleared for fewer saved cells, and the model could memorise "21700 and highly
    # charged always ignites". So the core set is used.
    feature_set = "core"
    features = FEATURE_SETS[feature_set]
    best = tuning[tuning["feature_set"] == feature_set].iloc[0]
    settings = {k: best[k].item() if hasattr(best[k], "item") else best[k] for k in SEARCH_SPACE}

    config = {"features": features, "feature_set": feature_set, "settings": settings,
              "min_readings": MIN_READINGS, "hold_seconds": HOLD_S, "trained_on_folds": list(TRAIN_FOLDS),
              "trained_on_experiments": sorted(data["experiment_id"].unique().tolist()),
              "trained_range": {f: [float(data[f].min()), float(data[f].max())] for f in features}}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, target, file in [("warning", WARNING_TARGET, "xgboost_model.json"),
                               ("critical", CRITICAL_TARGET, "xgboost_critical_model.json")]:
        n_trees = int(loss_curves(data, features, target, settings).mean(axis=0).argmin()) + 1
        held_out = held_out_predictions(data, features, target, settings, n_trees, TRAIN_FOLDS)
        threshold = choose_threshold(data[target], held_out)
        model = make_model(settings, features, n_trees).fit(data[features], data[target])
        model.save_model(MODEL_DIR / file)
        config[name] = {"file": file, "target": target, "n_trees": n_trees, "threshold": round(threshold, 4)}
        print(f"\n{name} model: {n_trees} trees, alarm at probability {threshold:.3f}")

    (MODEL_DIR / "model_config.json").write_text(json.dumps(config, indent=2))
    print("\nSaved models and settings to", MODEL_DIR)


if __name__ == "__main__":
    main()
