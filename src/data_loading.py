"""Loading and validating the sensor dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import DATASET_PATH, SENSOR_COLUMNS

REQUIRED_COLUMNS = ["timestamp", "equipment_id", *SENSOR_COLUMNS]


class DataValidationError(ValueError):
    """Raised when the sensor dataset fails basic sanity checks."""


def load_dataset(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load the sensor CSV and run structural validation.

    Ground-truth columns (`is_anomaly`, `anomaly_type`) are kept when
    present but are never treated as required, since inference-time data
    will not include them.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run data/generate_dataset.py first."
        )

    df = pd.read_csv(path, parse_dates=["timestamp"])
    validate_dataframe(df)
    return df


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate structural and value assumptions about sensor readings."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    if df.empty:
        raise DataValidationError("Dataset is empty.")

    for col in SENSOR_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column '{col}' must be numeric.")
        if df[col].isna().any():
            raise DataValidationError(f"Column '{col}' contains missing values.")
        if np.isinf(df[col].to_numpy(dtype=float)).any():
            raise DataValidationError(f"Column '{col}' contains infinite values.")

    if df.duplicated(subset=["timestamp", "equipment_id"]).any():
        raise DataValidationError("Duplicate (timestamp, equipment_id) rows found.")


def train_validation_split(
    df: pd.DataFrame, validation_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: a sensor stream must not be shuffled."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - validation_fraction))
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy()
