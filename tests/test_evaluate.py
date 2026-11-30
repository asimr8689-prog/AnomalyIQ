from __future__ import annotations

import numpy as np

from src.evaluate import evaluate_predictions


def test_perfect_predictions():
    y_true = np.array([0, 0, 1, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0])
    result = evaluate_predictions(y_true, y_pred)
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0
    assert result.anomaly_detection_rate == 1.0
    assert result.support_anomaly == 2
    assert result.support_normal == 3


def test_all_missed_anomalies():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])
    result = evaluate_predictions(y_true, y_pred)
    assert result.recall == 0.0
    assert result.anomaly_detection_rate == 0.0


def test_no_anomalies_present():
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])
    result = evaluate_predictions(y_true, y_pred)
    assert result.anomaly_detection_rate == 0.0
    assert result.support_anomaly == 0


def test_confusion_matrix_shape():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0])
    result = evaluate_predictions(y_true, y_pred)
    assert len(result.confusion_matrix) == 2
    assert all(len(row) == 2 for row in result.confusion_matrix)


def test_to_dict_rounding():
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    d = evaluate_predictions(y_true, y_pred).to_dict()
    assert set(d.keys()) == {
        "precision",
        "recall",
        "f1",
        "anomaly_detection_rate",
        "confusion_matrix",
        "support_normal",
        "support_anomaly",
    }
