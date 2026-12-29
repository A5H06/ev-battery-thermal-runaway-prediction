"""Predict ignition risk from surface temperatures. Used by the backend.

predict() takes the same input and returns the same fields as the XGBoost version,
so the backend can treat both models alike.

Try it from the project folder:
    python lstm_model/predict.py
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from lstm_model.model import ThermalLSTM, predict_windows  # noqa: E402
from lstm_model.preprocessing import MODEL_DIR, READINGS_FILE, make_windows, to_channels  # noqa: E402


@lru_cache(maxsize=1)
def load_model() -> tuple[dict, list[ThermalLSTM]]:
    """The settings and the networks. Their answers are averaged."""
    config = json.loads((MODEL_DIR / "model_config.json").read_text())
    s = config["settings"]
    models = []
    for weights in torch.load(MODEL_DIR / "lstm_model.pt", map_location="cpu", weights_only=True):
        model = ThermalLSTM(s["hidden"], s["layers"], s["dropout"])
        model.load_state_dict(weights)
        models.append(model.eval())
    return config, models


def min_readings() -> int:
    """Readings needed for one prediction: enough history, plus the alarm hold time."""
    config = load_model()[0]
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
    config, models = load_model()
    temps = check_input(temperatures)
    windows = make_windows(temps, config["settings"]["window"])
    probability = predict_windows(models, windows, config["scaler"])
    ready = np.arange(len(temps)) >= config["min_readings"] - 1
    probability[~ready] = np.nan
    out = pd.DataFrame({"second": np.arange(len(temps)), "surface_temp_c": temps,
                        "probability_180s": probability[:, 0], "probability_60s": probability[:, 1]})

    def held(column, threshold):
        over = (out[column] >= threshold).astype(float)
        return over.rolling(config["hold_seconds"]).min().eq(1)

    out["status"] = np.where(ready, "Safe", None)
    out.loc[held("probability_180s", config["warning"]["threshold"]), "status"] = "Warning"
    out.loc[held("probability_60s", config["critical"]["threshold"]), "status"] = "Critical"
    return out


def predict(temperatures) -> dict:
    """Risk now, given surface temperatures (°C) in time order, one per second."""
    config, _ = load_model()
    now = predict_series(temperatures).iloc[-1]
    channels = to_channels(make_windows(temperatures, config["settings"]["window"])[-1:])[0]
    low, high = config["trained_range"]["low"], config["trained_range"]["high"]
    return {
        "model": "lstm",
        "status": now["status"],
        "risk_score": round(float(now["probability_180s"]) * 100, 1),
        "probability_180s": round(float(now["probability_180s"]), 4),
        "probability_60s": round(float(now["probability_60s"]), 4),
        "early_warning": now["status"] != "Safe",
        "contributions": [],          # SHAP explanations are shown for XGBoost only
        "inside_tested_range": bool((channels >= low).all() and (channels <= high).all()),
    }


if __name__ == "__main__":
    readings = pd.read_csv(READINGS_FILE)
    # Exp 1 is a training cell, so this only shows that the function works.
    cell = readings[(readings["experiment_id"] == 1) & readings["before_event"]]["surface_temp_c"].to_numpy()
    print(f"Exp 1 (a training cell that ignited at {len(cell)} s)")
    for seconds in (200, 400, len(cell) - 60, len(cell)):
        result = predict(cell[:seconds])
        print(f"  After {seconds} s: {result['status']}, risk score {result['risk_score']}")
