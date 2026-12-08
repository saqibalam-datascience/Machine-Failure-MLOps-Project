"""Tests for FastAPI endpoints in app/api.py."""

from fastapi.testclient import TestClient
import pytest

from app import api
from machine_failure import step6_predict

VALID_INPUT = {
    "type": "M",
    "air_temperature": 298.9,
    "process_temperature": 310.6,
    "rotational_speed": 1679,
    "torque": 35.8,
    "tool_wear": 14,
}


@pytest.fixture
def client(monkeypatch, fitted_bundle):
    # Use the synthetic model and avoid writing to inference_logs.csv during tests
    monkeypatch.setattr(api, "load_model_bundle", lambda: fitted_bundle)
    monkeypatch.setattr(step6_predict, "log_inference", lambda *args, **kwargs: None)

    with TestClient(api.app) as c:
        yield c


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["docs"] == "/docs"


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_single(client):
    resp = client.post("/predict", json=VALID_INPUT)
    assert resp.status_code == 200
    assert resp.json()["prediction"] in (0, 1)


def test_predict_missing_torque(client):
    missing_torque = VALID_INPUT.copy()
    missing_torque["torque"] = None

    resp = client.post("/predict", json=missing_torque)
    assert resp.status_code == 200
    assert resp.json()["prediction"] in (0, 1)


def test_predict_rejects_bad_inputs(client):
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"type": "Z", "torque": 40.0}).status_code == 422

    bad_temp = VALID_INPUT.copy()
    bad_temp["air_temperature"] = 315.0
    bad_temp["process_temperature"] = 310.0
    assert client.post("/predict", json=bad_temp).status_code == 422


def test_predict_batch(client):
    row2 = VALID_INPUT.copy()
    row2["type"] = "L"
    row3 = VALID_INPUT.copy()
    row3["tool_wear"] = 200

    resp = client.post("/predict/batch", json=[VALID_INPUT, row2, row3])
    assert resp.status_code == 200
    assert len(resp.json()) == 3

    assert client.post("/predict/batch", json=[]).status_code == 422
