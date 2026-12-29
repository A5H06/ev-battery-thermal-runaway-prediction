"""Sample data for the dashboard. It is always labelled, and never presented as live data."""
from functools import lru_cache

import numpy as np
import pandas as pd

from backend.config import READINGS_FILE

LAB = {"source": "sample", "label": "SAMPLE DATA: real lab recording from NIST, not a live vehicle"}
SIMULATED = {"source": "simulated", "label": "SIMULATED DATA: invented values to show every chart, not a measurement"}
EXPERIMENTS = {"exp10": 10, "exp45": 45, "exp67": 67}      # all from the test set, so no model was trained on them
SAMPLES = {
    "exp10": {**LAB, "title": "Cell that ignited",
              "description": "Heated until it ignited after 636 seconds. The recording stops just before ignition."},
    "exp45": {**LAB, "title": "Cell that was saved",
              "description": "The heater was switched off in time. The cell cooled down and did not ignite."},
    "exp67": {**LAB, "title": "Difficult case",
              "description": "This cell reached 177 °C but never ignited. Expect alerts while it is hot, then a return to Safe."},
    "simulated": {**SIMULATED, "title": "Simulated battery",
                  "description": "Includes voltage, current and resistance, which the lab recordings do not have."},
}


def list_samples() -> list[dict]:
    return [{"id": key, **about} for key, about in SAMPLES.items()]


def simulated_readings() -> list[dict]:
    """Smooth invented curves. They only fill the charts and say nothing about real batteries."""
    s = np.arange(780)
    temperature = 25 + 150 * (1 - np.exp(-s / 420)) + 0.6 * np.exp((s - 520) / 60)
    damage = 1 / (1 + np.exp((135 - temperature) / 6))
    table = pd.DataFrame({
        "time_s": s, "temperature_c": temperature,
        "voltage_v": 3.95 - 0.0003 * s - 0.9 * damage + 0.004 * np.sin(s / 9),
        "current_a": np.where(s < 600, -12 + 0.5 * np.sin(s / 25), 0),
        "internal_resistance_mohm": 22 + 0.004 * s + 45 * damage})
    return table.astype(float).round(3).to_dict("records")


@lru_cache
def get_sample(sample_id: str) -> dict:
    if sample_id == "simulated":
        readings = simulated_readings()
    else:
        data = pd.read_csv(READINGS_FILE)
        data = data[(data["experiment_id"] == EXPERIMENTS[sample_id]) & data["before_event"]]
        readings = [{"time_s": float(t), "temperature_c": float(c)} for t, c in zip(data["time_s"], data["surface_temp_c"])]
    return {"id": sample_id, **SAMPLES[sample_id], "readings": readings}
