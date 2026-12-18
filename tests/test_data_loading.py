from __future__ import annotations

import pandas as pd
import pytest

from src.data_loading import (
    DataValidationError,
    train_validation_split,
    validate_dataframe,
)


def test_validate_dataframe_accepts_valid_frame(small_sensor_df):
    validate_dataframe(small_sensor_df)  # should not raise


def test_validate_dataframe_rejects_missing_column(small_sensor_df):
    bad = small_sensor_df.drop(columns=["temperature_c"])
    with pytest.raises(DataValidationError):
        validate_dataframe(bad)


def test_validate_dataframe_rejects_nan(small_sensor_df):
    bad = small_sensor_df.copy()
    bad.loc[0, "vibration_mm_s"] = float("nan")
    with pytest.raises(DataValidationError):
        validate_dataframe(bad)


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf")])
def test_validate_dataframe_rejects_infinite(small_sensor_df, bad_value):
    bad = small_sensor_df.copy()
    bad.loc[3, "pressure_bar"] = bad_value
    with pytest.raises(DataValidationError, match="infinite"):
        validate_dataframe(bad)


def test_validate_dataframe_rejects_non_numeric(small_sensor_df):
    bad = small_sensor_df.copy()
    bad["pressure_bar"] = bad["pressure_bar"].astype(str)
    with pytest.raises(DataValidationError):
        validate_dataframe(bad)


def test_validate_dataframe_rejects_empty():
    with pytest.raises(DataValidationError):
        validate_dataframe(pd.DataFrame())


def test_validate_dataframe_rejects_duplicates(small_sensor_df):
    bad = pd.concat([small_sensor_df, small_sensor_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError):
        validate_dataframe(bad)


def test_train_validation_split_fraction(small_sensor_df):
    train_df, val_df = train_validation_split(small_sensor_df, 0.25)
    assert len(train_df) + len(val_df) == len(small_sensor_df)
    assert len(val_df) == round(len(small_sensor_df) * 0.25)
    assert train_df["timestamp"].max() <= val_df["timestamp"].min()


def test_train_validation_split_invalid_fraction(small_sensor_df):
    with pytest.raises(ValueError):
        train_validation_split(small_sensor_df, 1.5)
