"""Unsupervised anomaly detection models and hyperparameter search.

Three families are compared, all trained without ever seeing the
ground-truth `is_anomaly` label:

- Isolation Forest: isolates points via random recursive partitioning.
- Local Outlier Factor (novelty mode): density-based local outlier score.
- One-Class SVM: learns a boundary around the dense "normal" region.

Ground-truth labels are used only *after* fitting, to score each
candidate's predictions on a held-out validation split and pick the best
hyperparameters/model. This is a standard "label-informed model
selection" pattern for unsupervised anomaly detection: labels never enter
the feature matrix or the `.fit()` call.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from config import ISOLATION_FOREST_GRID, LOF_GRID, ONE_CLASS_SVM_GRID, RANDOM_SEED


@dataclass
class ModelCandidate:
    name: str
    params: dict[str, Any]
    estimator: Any = field(repr=False)


def _grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(param_grid.keys())
    combos = itertools.product(*param_grid.values())
    return [dict(zip(keys, combo)) for combo in combos]


def build_isolation_forest_candidates() -> list[ModelCandidate]:
    candidates = []
    for params in _grid(ISOLATION_FOREST_GRID):
        est = IsolationForest(random_state=RANDOM_SEED, n_jobs=-1, **params)
        candidates.append(ModelCandidate("isolation_forest", params, est))
    return candidates


def build_lof_candidates() -> list[ModelCandidate]:
    candidates = []
    for params in _grid(LOF_GRID):
        est = LocalOutlierFactor(novelty=True, **params)
        candidates.append(ModelCandidate("local_outlier_factor", params, est))
    return candidates


def build_one_class_svm_candidates() -> list[ModelCandidate]:
    candidates = []
    for params in _grid(ONE_CLASS_SVM_GRID):
        est = OneClassSVM(**params)
        candidates.append(ModelCandidate("one_class_svm", params, est))
    return candidates


def build_all_candidates() -> list[ModelCandidate]:
    return (
        build_isolation_forest_candidates()
        + build_lof_candidates()
        + build_one_class_svm_candidates()
    )


def fit_candidate(candidate: ModelCandidate, X_train: np.ndarray) -> ModelCandidate:
    """Fit on unlabeled training features only."""
    candidate.estimator.fit(X_train)
    return candidate


def predict_labels(candidate: ModelCandidate, X: np.ndarray) -> np.ndarray:
    """Return binary predictions: 1 = anomaly, 0 = normal.

    All three estimators natively return {1: inlier, -1: outlier}; we
    remap to {0: normal, 1: anomaly} to match the ground-truth convention.
    """
    raw = candidate.estimator.predict(X)
    return (raw == -1).astype(int)


def anomaly_scores(candidate: ModelCandidate, X: np.ndarray) -> np.ndarray:
    """Return a continuous anomaly score where higher = more anomalous."""
    est = candidate.estimator
    if hasattr(est, "decision_function"):
        # decision_function is higher for inliers in sklearn's convention,
        # so we negate it to get "higher = more anomalous".
        return -est.decision_function(X)
    if hasattr(est, "score_samples"):
        return -est.score_samples(X)
    raise AttributeError(f"{est} exposes neither decision_function nor score_samples")


def dataframe_to_matrix(X: pd.DataFrame) -> np.ndarray:
    return X.to_numpy(dtype=float)
