"""Feature engineering for the anomaly detection models.

All features are derived strictly from sensor readings (never from the
ground-truth label columns), so the exact same pipeline can be applied at
training time and at inference time on a single new reading or a batch.
"""

from __future__ import annotations

import pandas as pd

from config import ROLLING_WINDOW, SENSOR_COLUMNS


def engineer_features(
    df: pd.DataFrame, window: int = ROLLING_WINDOW
) -> pd.DataFrame:
    """Add rolling statistics and cross-sensor ratios to the sensor frame.

    Expects rows already sorted chronologically per equipment. Rolling
    windows are computed per `equipment_id` group so streams from
    different machines never leak into one another.
    """
    df = df.copy()
    group_col = "equipment_id" if "equipment_id" in df.columns else None

    def _rolling(frame: pd.DataFrame) -> pd.DataFrame:
        for col in SENSOR_COLUMNS:
            roll = frame[col].rolling(window=window, min_periods=1)
            frame[f"{col}_roll_mean"] = roll.mean()
            frame[f"{col}_roll_std"] = roll.std().fillna(0.0)
            frame[f"{col}_delta"] = frame[col].diff().fillna(0.0)
        return frame

    if group_col:
        df = df.groupby(group_col, group_keys=False).apply(_rolling)
    else:
        df = _rolling(df)

    # Cross-sensor engineered ratios that capture joint equipment state.
    df["vibration_per_speed"] = df["vibration_mm_s"] / df["rotational_speed_rpm"].replace(
        0, pd.NA
    )
    df["vibration_per_speed"] = df["vibration_per_speed"].fillna(0.0)
    df["temp_per_load"] = df["temperature_c"] / (df["operating_load_pct"] + 1e-6)

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the ordered list of numeric feature columns used by models."""
    exclude = {"timestamp", "equipment_id", "is_anomaly", "anomaly_type"}
    return [c for c in df.columns if c not in exclude]
