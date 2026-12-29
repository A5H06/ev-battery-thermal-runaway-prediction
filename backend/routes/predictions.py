"""POST /predict/...: run the models."""
from fastapi import APIRouter, HTTPException

from backend.schemas.requests import PredictionRequest
from backend.schemas.responses import PredictionResponse
from backend.services import prediction
from backend.services.models import ModelUnavailable
from backend.services.readings import BadReadings

router = APIRouter(prefix="/predict", tags=["Predictions"])


def run(request: PredictionRequest, names: list[str]) -> dict:
    try:
        return prediction.predict(request, names)
    except BadReadings as error:
        raise HTTPException(422, str(error)) from error
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error


@router.post("/xgboost", response_model=PredictionResponse, summary="Predict with XGBoost only")
def predict_xgboost(request: PredictionRequest):
    return run(request, ["xgboost"])


@router.post("/lstm", response_model=PredictionResponse, summary="Predict with the LSTM only")
def predict_lstm(request: PredictionRequest):
    return run(request, ["lstm"])


@router.post("/compare", response_model=PredictionResponse, summary="Predict with both models")
def predict_compare(request: PredictionRequest):
    """If one model is unavailable, the answer comes from the other one and says so."""
    return run(request, ["xgboost", "lstm"])
