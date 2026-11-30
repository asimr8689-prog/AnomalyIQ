"""End-to-end training pipeline for AnomalyIQ.

Steps:
1. Load and validate the sensor dataset.
2. Chronological train/validation split.
3. Engineer features (rolling stats, deltas, ratios) on both splits.
4. Fit a StandardScaler on the engineered training features.
5. Fit every Isolation Forest / LOF / One-Class SVM candidate on the
   *unlabeled* scaled training features.
6. Score every candidate on the validation split against ground-truth
   labels (evaluation only) and pick the best by F1.
7. Persist the winning model, the scaler and run metadata.
8. Write an evaluation report and diagnostic plots.

Run with: `python -m src.train` from the project root (or `python main.py`).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    ARTIFACTS_DIR,
    DATASET_PATH,
    EVALUATION_REPORT_PATH,
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    SCALER_PATH,
    VALIDATION_FRACTION,
)
from src.data_loading import load_dataset, train_validation_split  # noqa: E402
from src.evaluate import evaluate_predictions  # noqa: E402
from src.features import engineer_features, feature_columns  # noqa: E402
from src.models import (  # noqa: E402
    anomaly_scores,
    build_all_candidates,
    dataframe_to_matrix,
    fit_candidate,
    predict_labels,
)
from src.preprocessing import fit_scaler, save_scaler, transform  # noqa: E402

sns.set_theme(style="whitegrid")


def _prepare_splits(dataset_path: Path = DATASET_PATH):
    df = load_dataset(dataset_path)
    train_df, val_df = train_validation_split(df, VALIDATION_FRACTION)

    train_feat = engineer_features(train_df)
    val_feat = engineer_features(val_df)

    cols = feature_columns(train_feat)
    X_train = train_feat[cols]
    X_val = val_feat[cols]
    y_val = val_feat["is_anomaly"].to_numpy()
    return X_train, X_val, y_val, cols, train_df, val_df


def _plot_model_comparison(results: list[dict], path: Path) -> None:
    names = [f"{r['model']}\n{r['label']}" for r in results]
    f1s = [r["metrics"]["f1"] for r in results]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=f1s, y=names, hue=names, legend=False, palette="viridis", ax=ax)
    ax.set_xlabel("F1 score (validation)")
    ax.set_title("Model / hyperparameter comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_confusion_matrix(cm: list[list[int]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["normal", "anomaly"],
        yticklabels=["normal", "anomaly"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix — best model (validation)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_score_distribution(scores: np.ndarray, y_true: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(
        x=scores[y_true == 0], color="#4C72B0", label="normal", stat="density",
        kde=True, alpha=0.5, ax=ax,
    )
    sns.histplot(
        x=scores[y_true == 1], color="#C44E52", label="anomaly", stat="density",
        kde=True, alpha=0.5, ax=ax,
    )
    ax.set_xlabel("Anomaly score (higher = more anomalous)")
    ax.set_title("Anomaly score distribution — best model (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_pca_scatter(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    from sklearn.decomposition import PCA

    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 6))
    correct = y_true == y_pred
    ax.scatter(
        coords[correct & (y_true == 0), 0], coords[correct & (y_true == 0), 1],
        c="#8EA7C1", s=14, label="normal (correct)", alpha=0.6,
    )
    ax.scatter(
        coords[correct & (y_true == 1), 0], coords[correct & (y_true == 1), 1],
        c="#C44E52", s=22, label="anomaly (detected)", alpha=0.8,
    )
    ax.scatter(
        coords[~correct, 0], coords[~correct, 1],
        c="#DD8452", s=22, marker="x", label="misclassified",
    )
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("2D PCA projection of detected anomalies (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_and_select_best(dataset_path: Path = DATASET_PATH) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, y_val, cols, train_df, val_df = _prepare_splits(dataset_path)

    scaler = fit_scaler(X_train)
    X_train_scaled = transform(scaler, X_train)
    X_val_scaled = transform(scaler, X_val)

    X_train_mat = dataframe_to_matrix(X_train_scaled)
    X_val_mat = dataframe_to_matrix(X_val_scaled)

    candidates = build_all_candidates()
    results = []
    best = None
    best_f1 = -1.0
    best_scores = None
    best_preds = None

    for candidate in candidates:
        fit_candidate(candidate, X_train_mat)
        preds = predict_labels(candidate, X_val_mat)
        scores = anomaly_scores(candidate, X_val_mat)
        metrics = evaluate_predictions(y_val, preds).to_dict()
        label = ", ".join(f"{k}={v}" for k, v in candidate.params.items())
        results.append({"model": candidate.name, "label": label, "params": candidate.params, "metrics": metrics})
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best = candidate
            best_scores = scores
            best_preds = preds

    assert best is not None, "No candidate models were evaluated."

    save_scaler(scaler, SCALER_PATH)
    joblib.dump(best.estimator, MODEL_PATH)

    metadata = {
        "model_name": best.name,
        "model_params": best.params,
        "feature_columns": cols,
        "rolling_window": 5,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train_rows": len(train_df),
        "n_validation_rows": len(val_df),
        "validation_metrics": next(
            r["metrics"] for r in results if r["model"] == best.name and r["params"] == best.params
        ),
        "notes": (
            "Ground-truth labels were used only to score candidates on the "
            "validation split and select hyperparameters; they were never "
            "part of the training feature matrix."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    best_result = next(
        r for r in results if r["model"] == best.name and r["params"] == best.params
    )
    report = {
        "best_model": best.name,
        "best_params": best.params,
        "best_metrics": best_result["metrics"],
        "all_candidates": results,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    EVALUATION_REPORT_PATH.write_text(json.dumps(report, indent=2))

    _plot_model_comparison(results, REPORTS_DIR / "model_comparison.png")
    _plot_confusion_matrix(best_result["metrics"]["confusion_matrix"], REPORTS_DIR / "confusion_matrix_best_model.png")
    _plot_score_distribution(best_scores, y_val, REPORTS_DIR / "anomaly_score_distribution.png")
    _plot_pca_scatter(X_val_mat, y_val, best_preds, REPORTS_DIR / "pca_anomaly_scatter.png")

    return report


if __name__ == "__main__":
    result = train_and_select_best()
    print(f"Best model: {result['best_model']} {result['best_params']}")
    print(json.dumps(result["best_metrics"], indent=2))
