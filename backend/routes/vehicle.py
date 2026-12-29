"""The simulated vehicle. Every answer says that it is simulated."""
from fastapi import APIRouter, HTTPException

from backend.config import MIN_READINGS
from backend.schemas.requests import PredictionRequest, VehicleConnect, VehicleControl
from backend.schemas.responses import VehicleState
from backend.services import prediction, vehicle
from backend.services.models import ModelUnavailable

router = APIRouter(prefix="/vehicle", tags=["Simulated vehicle"])
MODEL_COLUMNS = ("temperature_c", "voltage_v", "current_a", "internal_resistance_mohm")


def describe() -> dict:
    now = vehicle.session.snapshot()
    readings, answer, problem = now.pop("readings"), None, None
    if len(readings) >= MIN_READINGS:
        request = PredictionRequest(battery_id="simulated car", source="simulated", save_to_history=False,
                                    readings=[{c: r[c] for c in MODEL_COLUMNS} for r in readings])
        try:
            answer = prediction.predict(request, ["xgboost", "lstm"])
        except ModelUnavailable as error:
            problem = str(error)
    latest = readings[-1] if readings else None
    at_limit = latest is not None and now["sensor"] == "car" and latest["temperature_c"] >= vehicle.HIGHEST_CAR_VALUE
    return {**now, "label": vehicle.LABEL, "sensor_at_limit": at_limit, "sensor_note": vehicle.SENSOR_NOTES[now["sensor"]],
            "reading_count": len(readings), "readings_needed": MIN_READINGS,
            "latest": latest, "answer": answer, "problem": problem}


@router.get("", response_model=VehicleState, summary="The simulated car right now")
def get_vehicle():
    """Ask about once per second. The simulated car waits when nobody asks."""
    return describe()


@router.post("/connect", response_model=VehicleState, summary="Connect to a new simulated car")
def connect(request: VehicleConnect):
    """An earlier recording is thrown away."""
    vehicle.session.connect(request.sensor, request.speed)
    return describe()


@router.post("/control", response_model=VehicleState, summary="Overheat the simulated battery, or change the speed")
def control(request: VehicleControl):
    if not vehicle.session.control(request.heating, request.speed):
        raise HTTPException(409, "No simulated car is connected.")
    return describe()


@router.post("/disconnect", response_model=VehicleState, summary="Stop the recording and keep it")
def disconnect():
    vehicle.session.disconnect()
    return describe()
