from __future__ import annotations

import pytest

from src.predict import (
    ModelNotTrainedError,
    load_artifacts,
    predict_batch,
    readings_to_dataframe,
    validate_reading,
)


def test_validate_reading_accepts_valid():
    reading = {
        "temperature_c": 65.0,
        "vibration_mm_s": 2.0,
        "pressure_bar": 8.0,
        "rotational_speed_rpm": 1500.0,
        "operating_load_pct": 70.0,
    }
    validate_reading(reading)  # should not raise


def test_validate_reading_missing_field():
    reading = {"temperature_c": 65.0}
    with pytest.raises(ValueError):
        validate_reading(reading)


def test_validate_reading_non_numeric():
    reading = {
        "temperature_c": "hot",
        "vibration_mm_s": 2.0,
        "pressure_bar": 8.0,
        "rotational_speed_rpm": 1500.0,
        "operating_load_pct": 70.0,
    }
    with pytest.raises(ValueError):
        validate_reading(reading)


def test_readings_to_dataframe_fills_defaults():
    readings = [
        {
            "temperature_c": 65.0,
            "vibration_mm_s": 2.0,
            "pressure_bar": 8.0,
            "rotational_speed_rpm": 1500.0,
            "operating_load_pct": 70.0,
        }
    ]
    df = readings_to_dataframe(readings)
    assert "equipment_id" in df.columns
    assert "timestamp" in df.columns
    assert len(df) == 1


def test_load_artifacts_missing_raises(tmp_path):
    with pytest.raises(ModelNotTrainedError):
        load_artifacts(
            model_path=tmp_path / "missing_model.joblib",
            scaler_path=tmp_path / "missing_scaler.joblib",
            metadata_path=tmp_path / "missing_meta.json",
        )


def test_predict_batch_normal_reading(trained_artifacts):
    readings = [
        {
            "temperature_c": 65.0,
            "vibration_mm_s": 2.2,
            "pressure_bar": 8.0,
            "rotational_speed_rpm": 1500.0,
            "operating_load_pct": 70.0,
        }
    ]
    result = predict_batch(readings, trained_artifacts)
    assert len(result) == 1
    assert "is_anomaly" in result.columns
    assert "anomaly_score" in result.columns


def test_predict_batch_rejects_empty(trained_artifacts):
    with pytest.raises(ValueError):
        predict_batch([], trained_artifacts)


def test_predict_batch_detects_extreme_reading(trained_artifacts):
    readings = [
        {
            "temperature_c": 65.0 + i,
            "vibration_mm_s": 2.2,
            "pressure_bar": 8.0,
            "rotational_speed_rpm": 1500.0,
            "operating_load_pct": 70.0,
        }
        for i in range(10)
    ] + [
        {
            "temperature_c": 250.0,
            "vibration_mm_s": 20.0,
            "pressure_bar": 0.1,
            "rotational_speed_rpm": 50.0,
            "operating_load_pct": 100.0,
        }
    ]
    result = predict_batch(readings, trained_artifacts)
    # The final extreme reading should have the highest anomaly score.
    assert result["anomaly_score"].idxmax() == result.index[-1]
