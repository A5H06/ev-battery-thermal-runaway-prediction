"""Predict ignition risk from surface temperatures. Used by the backend.

Try it from the project folder:
    python xgboost_model/predict.py
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import DMatrix, XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from xgboost_model.preprocessing import MODEL_DIR, ROOT, compute_features  # noqa: E402

FEATURE_NAMES = {
    "surface_temp_c": "Surface temperature",
    "dT_dt_10s": "Heating rate over 10 s",
    "dT_dt_30s": "Heating rate over 30 s",
    "dT_dt_change_30s": "Change in heating rate",
}


@lru_cache(maxsize=1)
def load_models() -> tuple[dict, XGBClassifier, XGBClassifier]:
    config = json.loads((MODEL_DIR / "model_config.json").read_text())
    models = []
    for name in ("warning", "critical"):
        file = MODEL_DIR / config[name]["file"]
        if not file.exists():
            raise FileNotFoundError(file)      # clearer than XGBoost's own error
        model = XGBClassifier()
        model.load_model(file)
        models.append(model)
    return config, *models


def min_readings() -> int:
    """Readings needed for one prediction: enough history, plus the alarm hold time."""
    config = load_models()[0]
    return config["min_readings"] + config["hold_seconds"] - 1


def check_input(temperatures) -> np.ndarray:
    try:
        temps = np.asarray(temperatures, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Temperatures must all be numbers.") from None
    if temps.ndim != 1:
        raise ValueError("Send one list of temperatures.")
    if len(temps) < min_readings():
        raise ValueError(f"At least {min_readings()} readings are needed, one per second. Received {len(temps)}.")
    if not np.isfinite(temps).all():
        raise ValueError("Some temperatures are missing or not valid numbers.")
    if temps.min() < -50 or temps.max() > 1500:
        raise ValueError("Temperatures must be in °C, between -50 and 1500.")
    return temps


def predict_series(temperatures) -> pd.DataFrame:
    """Risk at every second. The first 40 rows have no prediction (too little history)."""
    config, warning_model, critical_model = load_models()
    features = compute_features(check_input(temperatures))[config["features"]]
    out = features.copy()
    out.insert(0, "second", np.arange(len(out)))
    ready = features.notna().all(axis=1)
    for name, model in (("probability_180s", warning_model), ("probability_60s", critical_model)):
        out[name] = np.nan
        out.loc[ready, name] = model.predict_proba(features[ready])[:, 1].astype(float)

    def held(column, threshold):
        over = (out[column] >= threshold).astype(float)
        return over.rolling(config["hold_seconds"]).min().eq(1)

    out["status"] = np.where(ready, "Safe", None)
    out.loc[held("probability_180s", config["warning"]["threshold"]), "status"] = "Warning"
    out.loc[held("probability_60s", config["critical"]["threshold"]), "status"] = "Critical"
    return out


def predict(temperatures) -> dict:
    """Risk now, given surface temperatures (°C) in time order, one per second."""
    config, warning_model, _ = load_models()
    now = predict_series(temperatures).iloc[-1]
    features = config["features"]
    row = pd.DataFrame([now[features].astype(float)])

    # SHAP values: how much each feature pushed this prediction up or down.
    effects = warning_model.get_booster().predict(DMatrix(row), pred_contribs=True)[0][:-1]
    contributions = [{"feature": f, "name": FEATURE_NAMES[f], "value": round(float(now[f]), 3),
                      "effect": round(float(e), 3), "direction": "raises risk" if e > 0 else "lowers risk"}
                     for f, e in zip(features, effects)]
    in_range = all(lo <= now[f] <= hi for f, (lo, hi) in config["trained_range"].items())
    return {
        "model": "xgboost",
        "status": now["status"],
        "risk_score": round(float(now["probability_180s"]) * 100, 1),
        "probability_180s": round(float(now["probability_180s"]), 4),
        "probability_60s": round(float(now["probability_60s"]), 4),
        "early_warning": now["status"] != "Safe",
        "contributions": sorted(contributions, key=lambda c: -abs(c["effect"])),
        "inside_tested_range": bool(in_range),
    }


if __name__ == "__main__":
    readings = pd.read_csv(ROOT / "datasets/cleaned/nist_timeseries_clean.csv")
    test = readings[(readings["experiment_id"] == 10) & readings["before_event"]]["surface_temp_c"].to_numpy()
    print(f"Exp 10 (a test-set cell that ignited at {len(test)} s)")
    for seconds in (200, 400, 500, len(test)):
        result = predict(test[:seconds])
        print(f"\nAfter {seconds} s: {result['status']}, risk score {result['risk_score']}")
        for c in result["contributions"][:2]:
            print(f"   {c['name']} = {c['value']} {c['direction']}")
