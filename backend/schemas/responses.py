"""What the API returns."""
from typing import Literal

from pydantic import BaseModel, Field

Level = Literal["Safe", "Warning", "Critical"]


class ModelHealth(BaseModel):
    available: bool
    problem: str | None = Field(None, description="Why the model cannot be used")


class Health(BaseModel):
    status: Literal["ok", "degraded", "unavailable"] = Field(
        description="ok: everything works. degraded: something is missing. unavailable: no model works")
    models: dict[str, ModelHealth]
    history_available: bool


class Contribution(BaseModel):
    feature: str
    name: str
    value: float
    effect: float = Field(description="SHAP value: above 0 raises the risk, below 0 lowers it")
    direction: str


class AlertChange(BaseModel):
    second: int
    level: Level


class ModelResult(BaseModel):
    available: bool
    problem: str | None = None
    title: str
    status: Level | None = Field(None, description="What the model says about the latest second")
    alert: Level | None = Field(None, description="Like status, but it stays on until the model has been calmer for a while")
    risk_score: float | None = Field(None, description="Chance of ignition within 180 s, from 0 to 100")
    probability_180s: float | None = None
    probability_60s: float | None = None
    early_warning: bool | None = None
    contributions: list[Contribution] = Field([], description="SHAP explanation. XGBoost only")
    inside_tested_range: bool | None = None
    alert_changes: list[AlertChange] = Field([], description="When the alert level changed")


class Overall(BaseModel):
    alert: Level
    risk_score: float
    from_model: str = Field(description="The model behind this score")
    message: str


class Agreement(BaseModel):
    same_alert: bool
    risk_difference: float = Field(description="LSTM risk score minus XGBoost risk score")


class ModelSeries(BaseModel):
    risk_score: list[float | None]
    probability_60s: list[float | None]
    status: list[Level | None]
    alert: list[Level | None]


class Series(BaseModel):
    """One value per second, for charts. null means not measured or not enough history yet."""
    second: list[int]
    temperature_c: list[float]
    heating_rate_10s: list[float | None] = Field(description="°C per second, over the last 10 s")
    heating_rate_30s: list[float | None] = Field(description="°C per second, over the last 30 s")
    heating_rate_change: list[float | None] = Field(description="How much the 10 s rate changed in 30 s")
    voltage_v: list[float | None]
    current_a: list[float | None]
    internal_resistance_mohm: list[float | None]
    models: dict[str, ModelSeries]


class PredictionResponse(BaseModel):
    battery_id: str
    source: str
    reading_count: int
    latest: dict[str, float | None] = Field(description="The last measurement. null means not measured")
    overall: Overall
    models: dict[str, ModelResult]
    agreement: Agreement | None = None
    notes: list[str]
    history_id: int | None = Field(None, description="null if it was not saved")
    series: Series


class HistoryItem(BaseModel):
    id: int
    created_at: str = Field(description="UTC time")
    battery_id: str
    source: str
    reading_count: int
    latest_temperature_c: float
    overall_alert: Level
    overall_risk_score: float
    overall_from_model: str
    xgboost_alert: Level | None
    xgboost_risk_score: float | None
    lstm_alert: Level | None
    lstm_risk_score: float | None


class History(BaseModel):
    total: int = Field(description="Predictions that match the filters, on all pages")
    items: list[HistoryItem]


class CsvCheck(BaseModel):
    valid: bool
    problems: list[str] = Field(description="Reasons the file cannot be used")
    notes: list[str]
    columns_found: list[str]
    row_count: int
    preview: list[dict]
    readings: list[dict] = Field(description="Ready to send to a /predict endpoint. Empty if not valid")


class SampleInfo(BaseModel):
    id: str
    title: str
    description: str
    label: str
    source: Literal["sample", "simulated"]
    is_live: Literal[False] = False


class Sample(SampleInfo):
    readings: list[dict]


class Exchange(BaseModel):
    sent: str
    received: str


class VehicleState(BaseModel):
    is_simulated: Literal[True] = True
    label: str
    state: Literal["off", "running", "ended"]
    reason: str | None = Field(None, description="Why the recording ended")
    speed: int
    sensor: Literal["car", "extra"]
    sensor_note: str
    sensor_at_limit: bool = Field(description="True: the battery may be hotter than shown, so a Safe result means nothing")
    heating: bool
    reading_count: int
    readings_needed: int
    latest: dict[str, float | None] | None = Field(None, description="The last reading, as decoded from the adapter")
    exchange: list[Exchange] = Field(description="The last requests to the adapter and its answers")
    answer: PredictionResponse | None = Field(None, description="null until there are enough readings")
    problem: str | None = Field(None, description="Why there is no prediction")
