"""Preprocessing pipeline: scaling of engineered feature matrices."""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import SCALER_PATH


def fit_scaler(X: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def transform(scaler: StandardScaler, X: pd.DataFrame) -> pd.DataFrame:
    scaled = scaler.transform(X)
    return pd.DataFrame(scaled, columns=X.columns, index=X.index)


def save_scaler(scaler: StandardScaler, path=SCALER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path=SCALER_PATH) -> StandardScaler:
    return joblib.load(path)
