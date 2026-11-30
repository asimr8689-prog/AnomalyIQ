from __future__ import annotations

import numpy as np

from src.features import engineer_features, feature_columns
from src.preprocessing import fit_scaler, transform


def test_scaler_zero_mean_unit_variance(small_sensor_df):
    featured = engineer_features(small_sensor_df)
    cols = feature_columns(featured)
    X = featured[cols]

    scaler = fit_scaler(X)
    X_scaled = transform(scaler, X)

    assert np.allclose(X_scaled.mean().to_numpy(), 0.0, atol=1e-8)
    stds = X_scaled.std(ddof=0).to_numpy()
    non_constant = stds[stds > 1e-8]
    assert np.allclose(non_constant, 1.0, atol=1e-6)


def test_transform_preserves_shape_and_columns(small_sensor_df):
    featured = engineer_features(small_sensor_df)
    cols = feature_columns(featured)
    X = featured[cols]
    scaler = fit_scaler(X)
    X_scaled = transform(scaler, X)
    assert X_scaled.shape == X.shape
    assert list(X_scaled.columns) == list(X.columns)
