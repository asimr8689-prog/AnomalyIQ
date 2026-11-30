"""Pydantic request/response models for the AnomalyIQ API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class SensorReading(BaseModel):
    timestamp: str | None = Field(
        default=None, description="ISO-8601 timestamp; defaults to now if omitted."
    )
    equipment_id: str | None = Field(default=None, description="Equipment identifier.")
    temperature_c: float = Field(..., description="Temperature in degrees Celsius.")
    vibration_mm_s: float = Field(..., description="Vibration velocity in mm/s.")
    pressure_bar: float = Field(..., description="Pressure in bar.")
    rotational_speed_rpm: float = Field(..., description="Rotational speed in RPM.")
    operating_load_pct: float = Field(..., ge=0, le=150, description="Operating load, percent.")

    @field_validator(
        "temperature_c", "vibration_mm_s", "pressure_bar", "rotational_speed_rpm"
    )
    @classmethod
    def _must_be_finite(cls, v: float) -> float:
        if v != v or v in (float("inf"), float("-inf")):  # NaN / inf check
            raise ValueError("Sensor values must be finite numbers.")
        return v


class DetectionResult(BaseModel):
    equipment_id: str
    timestamp: str
    is_anomaly: bool
    anomaly_score: float


class DetectRequest(BaseModel):
    reading: SensorReading


class DetectBatchRequest(BaseModel):
    readings: list[SensorReading] = Field(..., min_length=1, max_length=5000)


class DetectBatchResponse(BaseModel):
    results: list[DetectionResult]
    anomaly_count: int
    total_count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None


class ModelInfoResponse(BaseModel):
    model_name: str
    model_params: dict
    feature_columns: list[str]
    trained_at_utc: str
    validation_metrics: dict
    n_train_rows: int
    n_validation_rows: int
