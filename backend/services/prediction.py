"""Runs one or both models on the same readings and builds the answer."""
import logging

import pandas as pd

from backend.config import MAIN_MODEL
from backend.database import history
from backend.schemas.requests import PredictionRequest
from backend.services.alerts import alert_changes, explain, hold_alerts
from backend.services.models import MODELS, ModelUnavailable
from backend.services.readings import UNUSED, check_times
from data_preparation.features import compute_features

log = logging.getLogger("backend.prediction")


def as_list(values: pd.Series, digits: int | None = None) -> list:
    """A list for JSON, where missing values become null."""
    if digits is not None:
        values = values.astype(float).round(digits)
    return values.astype(object).where(values.notna(), None).tolist()


def run_model(name: str, temperatures: list[float]) -> tuple[dict, dict | None]:
    """The result of one model, and its values for every second."""
    model = MODELS[name]
    try:
        latest, seconds = model.predict(temperatures)
    except ModelUnavailable:
        return {"available": False, "problem": model.problem, "title": model.title}, None
    alerts = hold_alerts(seconds["status"])
    result = {**latest, "available": True, "title": model.title, "alert": alerts.iloc[-1],
              "alert_changes": alert_changes(alerts)}
    return result, {"risk_score": as_list(seconds["probability_180s"] * 100, 1),
                    "probability_60s": as_list(seconds["probability_60s"], 4),
                    "status": as_list(seconds["status"]), "alert": as_list(alerts)}


def build_notes(readings: pd.DataFrame, results: dict, used: dict) -> list[str]:
    notes = []
    given = [text for column, text in UNUSED.items() if readings[column].notna().any()]
    if given:
        names = " and ".join([", ".join(given[:-1]), given[-1]] if len(given) > 1 else given)
        notes.append(f"The models use temperature only. The {names} values are shown but not used, "
                     "because the training data did not include them.")
    if any(not r["inside_tested_range"] for r in used.values()):
        notes.append("The latest readings are outside the range the models were trained on, so be extra careful with this result.")
    if len({r["alert"] for r in used.values()}) > 1:
        notes.append("The two models disagree. Look at both before drawing a conclusion.")
    notes += [f"{r['title']} is unavailable. {r['problem']}" for r in results.values() if not r["available"]]
    return notes


def predict(request: PredictionRequest, names: list[str]) -> dict:
    """Raises BadReadings for unusable input and ModelUnavailable if none of the models works."""
    readings = pd.DataFrame([r.model_dump() for r in request.readings])
    check_times([r.time_s for r in request.readings])
    temperatures = readings["temperature_c"].tolist()

    results, series = {}, {}
    for name in names:
        results[name], per_second = run_model(name, temperatures)
        if per_second:
            series[name] = per_second
    used = {n: r for n, r in results.items() if r["available"]}
    if not used:
        raise ModelUnavailable(" ".join(f"{r['title']} is unavailable. {r['problem']}" for r in results.values()))

    main = MAIN_MODEL if MAIN_MODEL in used else next(iter(used))
    overall = {"alert": used[main]["alert"], "risk_score": used[main]["risk_score"], "from_model": main,
               "message": explain(used[main]["status"], used[main]["alert"])}
    agreement = None
    if len(used) == 2:
        agreement = {"same_alert": used["xgboost"]["alert"] == used["lstm"]["alert"],
                     "risk_difference": round(used["lstm"]["risk_score"] - used["xgboost"]["risk_score"], 1)}

    features = compute_features(temperatures)
    measured = {c: as_list(readings[c]) for c in ("temperature_c", *UNUSED)}
    answer = {
        "battery_id": request.battery_id, "source": request.source, "reading_count": len(readings),
        "latest": {c: values[-1] for c, values in measured.items()},
        "overall": overall, "models": results, "agreement": agreement,
        "notes": build_notes(readings, results, used),
        "series": {"second": list(range(len(readings))), **measured, "models": series,
                   "heating_rate_10s": as_list(features["dT_dt_10s"], 4),
                   "heating_rate_30s": as_list(features["dT_dt_30s"], 4),
                   "heating_rate_change": as_list(features["dT_dt_change_30s"], 4)},
        "history_id": None,
    }
    if not request.save_to_history:
        return answer
    try:
        answer["history_id"] = history.save(answer)
    except history.DatabaseError:       # a full or locked disk must not hide a warning
        log.exception("The prediction could not be saved")
        answer["notes"].append("This prediction could not be saved to the history.")
    return answer
