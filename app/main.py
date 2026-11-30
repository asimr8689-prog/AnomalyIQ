"""FastAPI application exposing the AnomalyIQ anomaly detector.

Endpoints:
- GET  /health        — liveness + whether the trained model is loaded.
- POST /detect         — score a single sensor reading.
- POST /detect/batch   — score a batch of sensor readings.
- GET  /model/info     — metadata about the currently loaded model.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from config import API_DESCRIPTION, API_TITLE, API_VERSION
from app.schemas import (
    DetectBatchRequest,
    DetectBatchResponse,
    DetectRequest,
    DetectionResult,
    HealthResponse,
    ModelInfoResponse,
)
from src.predict import ModelNotTrainedError, load_artifacts, predict_batch

logger = logging.getLogger("anomalyiq.api")

app = FastAPI(title=API_TITLE, description=API_DESCRIPTION, version=API_VERSION)


@lru_cache(maxsize=1)
def _get_artifacts():
    """Load model/scaler/metadata once per process, cached thereafter."""
    return load_artifacts()


def _try_get_artifacts():
    try:
        return _get_artifacts()
    except ModelNotTrainedError:
        return None


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    artifacts = _try_get_artifacts()
    if artifacts is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=artifacts.metadata.get("model_name"),
    )


@app.post("/detect", response_model=DetectionResult)
def detect(request: DetectRequest) -> DetectionResult:
    artifacts = _try_get_artifacts()
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not available.")

    reading_dict = request.reading.model_dump(exclude_none=True)
    try:
        result_df = predict_batch([reading_dict], artifacts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    row = result_df.iloc[0]
    return DetectionResult(
        equipment_id=str(row["equipment_id"]),
        timestamp=str(row["timestamp"]),
        is_anomaly=bool(row["is_anomaly"]),
        anomaly_score=float(row["anomaly_score"]),
    )


@app.post("/detect/batch", response_model=DetectBatchResponse)
def detect_batch(request: DetectBatchRequest) -> DetectBatchResponse:
    artifacts = _try_get_artifacts()
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not available.")

    readings = [r.model_dump(exclude_none=True) for r in request.readings]
    try:
        result_df = predict_batch(readings, artifacts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    results = [
        DetectionResult(
            equipment_id=str(row["equipment_id"]),
            timestamp=str(row["timestamp"]),
            is_anomaly=bool(row["is_anomaly"]),
            anomaly_score=float(row["anomaly_score"]),
        )
        for _, row in result_df.iterrows()
    ]
    anomaly_count = sum(1 for r in results if r.is_anomaly)
    return DetectBatchResponse(
        results=results, anomaly_count=anomaly_count, total_count=len(results)
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    artifacts = _try_get_artifacts()
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not available.")
    meta = artifacts.metadata
    return ModelInfoResponse(
        model_name=meta["model_name"],
        model_params=meta["model_params"],
        feature_columns=meta["feature_columns"],
        trained_at_utc=meta["trained_at_utc"],
        validation_metrics=meta["validation_metrics"],
        n_train_rows=meta["n_train_rows"],
        n_validation_rows=meta["n_validation_rows"],
    )
