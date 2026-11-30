"""Evaluation metrics for anomaly detection predictions.

All functions compare model predictions against the synthetic
ground-truth labels, which are used here for evaluation only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


@dataclass
class EvaluationResult:
    precision: float
    recall: float
    f1: float
    anomaly_detection_rate: float
    confusion_matrix: list[list[int]]
    support_normal: int
    support_anomaly: int

    def to_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "anomaly_detection_rate": round(self.anomaly_detection_rate, 4),
            "confusion_matrix": self.confusion_matrix,
            "support_normal": self.support_normal,
            "support_anomaly": self.support_anomaly,
        }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> EvaluationResult:
    """Compute precision/recall/F1/confusion matrix/detection rate.

    `anomaly_detection_rate` is recall restricted to the anomaly class,
    i.e. the fraction of true anomalies the model flagged — the metric
    that matters most for predictive-maintenance use cases where missed
    faults are costly.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    n_anomaly = int((y_true == 1).sum())
    n_normal = int((y_true == 0).sum())
    detected = int(((y_true == 1) & (y_pred == 1)).sum())
    detection_rate = detected / n_anomaly if n_anomaly else 0.0

    return EvaluationResult(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        anomaly_detection_rate=detection_rate,
        confusion_matrix=cm.tolist(),
        support_normal=n_normal,
        support_anomaly=n_anomaly,
    )
