from __future__ import annotations

import numpy as np

from src.models import (
    anomaly_scores,
    build_all_candidates,
    build_isolation_forest_candidates,
    build_lof_candidates,
    build_one_class_svm_candidates,
    fit_candidate,
    predict_labels,
)


def test_build_candidates_nonempty():
    assert len(build_isolation_forest_candidates()) > 0
    assert len(build_lof_candidates()) > 0
    assert len(build_one_class_svm_candidates()) > 0
    assert len(build_all_candidates()) == (
        len(build_isolation_forest_candidates())
        + len(build_lof_candidates())
        + len(build_one_class_svm_candidates())
    )


def test_fit_predict_isolation_forest_roundtrip():
    rng = np.random.default_rng(0)
    X_train = rng.normal(0, 1, size=(200, 3))
    X_test = np.vstack([rng.normal(0, 1, size=(20, 3)), rng.normal(10, 1, size=(5, 3))])

    candidate = build_isolation_forest_candidates()[0]
    fit_candidate(candidate, X_train)
    preds = predict_labels(candidate, X_test)
    scores = anomaly_scores(candidate, X_test)

    assert preds.shape == (25,)
    assert set(np.unique(preds)).issubset({0, 1})
    # The 5 far-away points should score as more anomalous on average.
    assert scores[20:].mean() > scores[:20].mean()


def test_fit_predict_lof_roundtrip():
    rng = np.random.default_rng(1)
    X_train = rng.normal(0, 1, size=(200, 3))
    X_test = rng.normal(0, 1, size=(10, 3))

    candidate = build_lof_candidates()[0]
    fit_candidate(candidate, X_train)
    preds = predict_labels(candidate, X_test)
    assert preds.shape == (10,)
    assert set(np.unique(preds)).issubset({0, 1})


def test_fit_predict_one_class_svm_roundtrip():
    rng = np.random.default_rng(2)
    X_train = rng.normal(0, 1, size=(150, 3))
    X_test = rng.normal(0, 1, size=(10, 3))

    candidate = build_one_class_svm_candidates()[0]
    fit_candidate(candidate, X_train)
    preds = predict_labels(candidate, X_test)
    assert preds.shape == (10,)
    assert set(np.unique(preds)).issubset({0, 1})
