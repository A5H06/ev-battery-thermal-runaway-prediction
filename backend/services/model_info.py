"""Facts about the models, read from the files that training and evaluation saved."""
import json
import logging
from functools import lru_cache

import pandas as pd

from backend.config import CLEAR_AFTER_S, COMPARISON_DIR, DISCLAIMER, MAIN_MODEL, METRICS_DIR, MIN_READINGS, ROOT
from backend.services.models import MODELS

log = logging.getLogger("backend.model_info")
LIMITATIONS = [
    "Tested only on single cells warmed by a heater in a lab, not on battery packs or cars.",
    "Uses surface temperature only. The training data had no voltage, current or resistance.",
    "Most cells that were saved still caused an alarm, because they were on course to ignite until the heater stopped.",
    "Based on 75 experiments, so small differences between the models may be luck.",
]


def read_table(name: str) -> pd.DataFrame | None:
    path = COMPARISON_DIR / name
    return pd.read_csv(path) if path.exists() else None


def read_json(name: str) -> dict | None:
    path = COMPARISON_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


def records(table: pd.DataFrame | None) -> list[dict]:
    return [] if table is None else table.astype(object).where(table.notna(), None).to_dict("records")


@lru_cache
def calibration(name: str) -> list[dict]:
    """When a model said 60 to 80%, how often did ignition really follow? Lab data, held-out predictions."""
    path = METRICS_DIR / f"{name}_predictions.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path, usecols=["probability_warning", "ignition_within_180s"])
    edges = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0]
    groups = data.groupby(pd.cut(data["probability_warning"], edges, include_lowest=True, labels=False))
    return [{"from_score": edges[int(i)] * 100, "to_score": edges[int(i) + 1] * 100, "readings": len(g),
             "average_score": round(g["probability_warning"].mean() * 100, 1),
             "ignition_followed_percent": round(g["ignition_within_180s"].mean() * 100, 1)} for i, g in groups]


def describe(name: str) -> dict:
    model, config_file = MODELS[name], ROOT / f"{name}_model/saved_model/model_config.json"
    info = {"title": model.title, "available": model.available, "problem": model.problem,
            "calibration": calibration(name)}
    try:
        config = json.loads(config_file.read_text())
        info |= {"settings": config["settings"], "warning_level": round(config["warning"]["threshold"] * 100, 1),
                 "critical_level_60s_probability": config["critical"]["threshold"],
                 "trained_on_experiments": len(config["trained_on_experiments"]),
                 "inputs": config.get("features") or [f"The last {config['settings']['window']} temperatures"]}
    except (OSError, ValueError, KeyError):
        log.warning("The settings of %s could not be read", model.title)    # `problem` already says why
    return info


def model_info() -> dict:
    return {
        "main_model": MAIN_MODEL,
        "models": {name: describe(name) for name in MODELS},
        "risk_score_meaning": "The model's estimated chance of ignition within 180 seconds, times 100. "
                              "The calibration table shows how this matched reality in the lab data.",
        "input_used": ["temperature_c"],
        "input_shown_only": ["voltage_v", "current_a", "internal_resistance_mohm"],
        "readings_needed": MIN_READINGS, "seconds_between_readings": 1,
        "alert_clears_after_seconds": CLEAR_AFTER_S,
        "limitations": LIMITATIONS, "disclaimer": DISCLAIMER,
    }


def model_comparison() -> dict:
    """Everything from Phase 7. Empty parts mean that evaluation/compare.py has not been run."""
    scores = {}
    path = COMPARISON_DIR / "comparison_table.csv"
    if path.exists():
        table = pd.read_csv(path, index_col=0, header=[0, 1])
        for part in ("test_set", "all_75_in_rotation"):
            both = table[part].astype(object).where(table[part].notna(), None)
            scores[part] = {model: both[model].to_dict() for model in both}
    noise = read_table("noise_test.csv")
    if noise is not None:
        noise = noise.drop(columns="repeat").groupby(["model", "noise_c"], as_index=False).mean().round(4)
    return {"scores": scores, "differences": records(read_table("differences.csv")),
            "per_experiment": records(read_table("per_experiment.csv")),
            "cooling_full_recordings": records(read_table("cooling_check.csv")),
            "noise_test_simulated": records(noise),
            "speed": read_json("benchmark.json") or {}, "disagreements": read_json("disagreements.json") or {}}
