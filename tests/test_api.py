"""API tests. Skipped automatically if FastAPI/httpx are not installed in
the current environment (see README limitations)."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import _get_artifacts, app  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_cache():
    _get_artifacts.cache_clear()
    yield
    _get_artifacts.cache_clear()


@pytest.fixture()
def client():
    return TestClient(app)


VALID_READING = {
    "temperature_c": 65.0,
    "vibration_mm_s": 2.2,
    "pressure_bar": 8.0,
    "rotational_speed_rpm": 1500.0,
    "operating_load_pct": 70.0,
}


def test_health_ok_when_trained(client):
    # Requires `python main.py train` to have run so artifacts exist.
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in {"ok", "degraded"}


def test_detect_single_reading(client):
    resp = client.post("/detect", json={"reading": VALID_READING})
    if resp.status_code == 503:
        pytest.skip("Model artifacts not trained in this environment.")
    assert resp.status_code == 200
    body = resp.json()
    assert "is_anomaly" in body
    assert "anomaly_score" in body


def test_detect_rejects_missing_field(client):
    bad_reading = dict(VALID_READING)
    del bad_reading["temperature_c"]
    resp = client.post("/detect", json={"reading": bad_reading})
    assert resp.status_code == 422


def test_detect_batch(client):
    resp = client.post("/detect/batch", json={"readings": [VALID_READING, VALID_READING]})
    if resp.status_code == 503:
        pytest.skip("Model artifacts not trained in this environment.")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_count"] == 2
    assert len(body["results"]) == 2


def test_detect_batch_rejects_empty(client):
    resp = client.post("/detect/batch", json={"readings": []})
    assert resp.status_code == 422


def test_model_info(client):
    resp = client.get("/model/info")
    if resp.status_code == 503:
        pytest.skip("Model artifacts not trained in this environment.")
    assert resp.status_code == 200
    body = resp.json()
    assert "model_name" in body
    assert "validation_metrics" in body
