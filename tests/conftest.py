from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def small_sensor_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="5min"),
            "equipment_id": "PUMP-TEST",
            "temperature_c": rng.normal(65, 3, n),
            "vibration_mm_s": rng.normal(2.2, 0.3, n),
            "pressure_bar": rng.normal(8.0, 0.4, n),
            "rotational_speed_rpm": rng.normal(1500, 30, n),
            "operating_load_pct": rng.normal(70, 6, n),
        }
    )
    df["is_anomaly"] = 0
    df.loc[35:, "is_anomaly"] = 1
    df.loc[35:, "temperature_c"] += 40
    df["anomaly_type"] = np.where(df["is_anomaly"] == 1, "overheat_spike", "normal")
    return df


@pytest.fixture()
def trained_artifacts(tmp_path, small_sensor_df):
    """Fit a tiny model end-to-end and return in-memory artifacts (no disk)."""
    from src.features import engineer_features, feature_columns
    from src.models import (
        ModelCandidate,
        dataframe_to_matrix,
        fit_candidate,
    )
    from src.preprocessing import fit_scaler, transform
    from sklearn.ensemble import IsolationForest

    featured = engineer_features(small_sensor_df)
    cols = feature_columns(featured)
    X = featured[cols]

    scaler = fit_scaler(X)
    X_scaled = transform(scaler, X)
    candidate = ModelCandidate(
        name="isolation_forest",
        params={"n_estimators": 50, "contamination": 0.1},
        estimator=IsolationForest(n_estimators=50, contamination=0.1, random_state=0),
    )
    fit_candidate(candidate, dataframe_to_matrix(X_scaled))

    metadata = {
        "model_name": candidate.name,
        "model_params": candidate.params,
        "feature_columns": cols,
        "trained_at_utc": "2026-01-01T00:00:00+00:00",
        "n_train_rows": len(small_sensor_df),
        "n_validation_rows": 0,
        "validation_metrics": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
    }

    from src.predict import LoadedArtifacts

    return LoadedArtifacts(
        estimator=candidate.estimator,
        scaler=scaler,
        metadata=metadata,
        feature_columns=cols,
    )
