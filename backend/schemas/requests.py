"""What the API accepts. FastAPI checks every request against these rules."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.config import MAX_READINGS, MIN_READINGS

Number = Annotated[float, Field(allow_inf_nan=False)]


class Reading(BaseModel):
    """One second of measurements. Only temperature is used by the models."""
    model_config = ConfigDict(extra="forbid")

    temperature_c: Annotated[Number, Field(ge=-50, le=1500, description="Surface temperature in °C")]
    time_s: Annotated[Number, Field(ge=0)] | None = Field(None, description="Seconds since the start")
    voltage_v: Annotated[Number, Field(ge=-1000, le=1000)] | None = Field(None, description="Shown, not used")
    current_a: Annotated[Number, Field(ge=-5000, le=5000)] | None = Field(None, description="Shown, not used")
    internal_resistance_mohm: Annotated[Number, Field(ge=0, le=1e6)] | None = Field(None, description="Shown, not used")


class PredictionRequest(BaseModel):
    """Readings in time order, exactly one per second."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "battery_id": "demo-cell", "source": "manual",
        "readings": [{"temperature_c": 25 + 0.4 * s} for s in range(MIN_READINGS)]}]})

    battery_id: Annotated[str, Field(min_length=1, max_length=50)] = "unnamed"
    source: Literal["manual", "csv", "sample", "simulated"] = "manual"
    save_to_history: bool = Field(True, description="False when only looking back through a recording")
    readings: Annotated[list[Reading], Field(min_length=MIN_READINGS, max_length=MAX_READINGS)]


Speed = Literal[1, 10, 30]


class VehicleConnect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor: Literal["car", "extra"] = Field("extra", description="car: like a Kona or Niro. extra: a made-up sensor that reads higher")
    speed: Speed = Field(10, description="Seconds of driving per real second")


class VehicleControl(BaseModel):
    """Leave out what should stay the same."""
    model_config = ConfigDict(extra="forbid")

    heating: bool | None = None
    speed: Speed | None = None
