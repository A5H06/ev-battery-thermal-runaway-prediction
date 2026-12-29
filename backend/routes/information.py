"""GET routes: health, facts about the models, and prediction history."""
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query

from backend.database import history
from backend.schemas.responses import Health, History, Level
from backend.services import model_info
from backend.services.models import MODELS

router = APIRouter()


@router.get("/health", response_model=Health, tags=["Status"], summary="Is everything working?")
def health():
    working = [m.available for m in MODELS.values()]
    database = history.is_available()
    status = "unavailable" if not any(working) else "ok" if all(working) and database else "degraded"
    return {"status": status, "history_available": database,
            "models": {n: {"available": m.available, "problem": m.problem} for n, m in MODELS.items()}}


@router.get("/model-info", tags=["Models"], summary="Settings, inputs, calibration and limits of both models")
def get_model_info() -> dict:
    return model_info.model_info()


@router.get("/model-comparison", tags=["Models"], summary="Results of the Phase 7 comparison")
def get_model_comparison() -> dict:
    return model_info.model_comparison()


@router.get("/history", response_model=History, tags=["History"], summary="Earlier predictions, newest first")
def get_history(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000_000)] = 0,
    alert: Level | None = None,
    alerts_only: Annotated[bool, Query(description="Leave out Safe results")] = False,
    source: Literal["manual", "csv", "sample", "simulated"] | None = None,
):
    try:
        return history.find(limit, offset, alert, alerts_only, source)
    except history.DatabaseError as error:
        raise HTTPException(503, "The prediction history is not available right now.") from error
