"""Inference utilities: load persisted artifacts and score new readings.

New readings arrive without the rolling history available at training
time. We still run them through the same `engineer_features` function
(with `min_periods=1`), so a single reading degrades gracefully to
roll_mean == value and roll_std == 0, while a batch of readings for the
same equipment benefits from the full rolling context.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config import METADATA_PATH, MODEL_PATH, SCALER_PATH, SENSOR_COLUMNS
from src.features import engineer_features
from src.models import ModelCandidate, anomaly_scores, predict_labels


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested before artifacts exist."""


@dataclass
class LoadedArtifacts:
    estimator: Any
    scaler: Any
    metadata: dict
    feature_columns: list[str]


def load_artifacts(
    model_path: Path = MODEL_PATH,
    scaler_path: Path = SCALER_PATH,
    metadata_path: Path = METADATA_PATH,
) -> LoadedArtifacts:
    for path in (model_path, scaler_path, metadata_path):
        if not Path(path).exists():
            raise ModelNotTrainedError(
                f"Required artifact missing: {path}. Run `python -m src.train` first."
            )
    estimator = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    metadata = json.loads(Path(metadata_path).read_text())
    return LoadedArtifacts(
        estimator=estimator,
        scaler=scaler,
        metadata=metadata,
        feature_columns=metadata["feature_columns"],
    )


def validate_reading(reading: dict) -> None:
    missing = [c for c in SENSOR_COLUMNS if c not in reading]
    if missing:
        raise ValueError(f"Reading is missing required sensor fields: {missing}")
    for c in SENSOR_COLUMNS:
        value = reading[c]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"Sensor field '{c}' must be numeric, got {value!r}")


def readings_to_dataframe(readings: list[dict]) -> pd.DataFrame:
    for r in readings:
        validate_reading(r)
    df = pd.DataFrame(readings)
    if "equipment_id" not in df.columns:
        df["equipment_id"] = "UNKNOWN"
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="5min")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def predict_batch(readings: list[dict], artifacts: LoadedArtifacts) -> pd.DataFrame:
    if not readings:
        raise ValueError("At least one reading is required.")

    df = readings_to_dataframe(readings)
    df = df.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)
    featured = engineer_features(df)

    missing_cols = [c for c in artifacts.feature_columns if c not in featured.columns]
    if missing_cols:
        raise ValueError(f"Internal feature mismatch: missing {missing_cols}")

    X = featured[artifacts.feature_columns]
    X_scaled = artifacts.scaler.transform(X)

    candidate = ModelCandidate(
        name=artifacts.metadata["model_name"],
        params=artifacts.metadata["model_params"],
        estimator=artifacts.estimator,
    )
    preds = predict_labels(candidate, X_scaled)
    scores = anomaly_scores(candidate, X_scaled)

    result = df[["timestamp", "equipment_id", *SENSOR_COLUMNS]].copy()
    result["is_anomaly"] = preds.astype(bool)
    result["anomaly_score"] = scores
    return result
