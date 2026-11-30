from __future__ import annotations

from config import SENSOR_COLUMNS
from src.features import engineer_features, feature_columns


def test_engineer_features_adds_expected_columns(small_sensor_df):
    out = engineer_features(small_sensor_df)
    for col in SENSOR_COLUMNS:
        assert f"{col}_roll_mean" in out.columns
        assert f"{col}_roll_std" in out.columns
        assert f"{col}_delta" in out.columns
    assert "vibration_per_speed" in out.columns
    assert "temp_per_load" in out.columns


def test_engineer_features_no_missing_values(small_sensor_df):
    out = engineer_features(small_sensor_df)
    numeric = out.select_dtypes(include="number")
    assert not numeric.isna().any().any()


def test_feature_columns_excludes_labels(small_sensor_df):
    out = engineer_features(small_sensor_df)
    cols = feature_columns(out)
    assert "is_anomaly" not in cols
    assert "anomaly_type" not in cols
    assert "timestamp" not in cols
    assert "equipment_id" not in cols
    assert "temperature_c" in cols


def test_engineer_features_single_row():
    import pandas as pd

    df = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-01-01")],
            "equipment_id": ["X"],
            "temperature_c": [65.0],
            "vibration_mm_s": [2.0],
            "pressure_bar": [8.0],
            "rotational_speed_rpm": [1500.0],
            "operating_load_pct": [70.0],
        }
    )
    out = engineer_features(df)
    assert out.loc[0, "temperature_c_roll_mean"] == 65.0
    assert out.loc[0, "temperature_c_roll_std"] == 0.0
    assert out.loc[0, "temperature_c_delta"] == 0.0
